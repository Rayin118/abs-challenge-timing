"""感知模型的共用部分：挑戰機會樣本、最大概似估計、參數向量拆解、主觀機率對照表。

05 估計模型並把結果存成 perception.pkl，06（模型化的實際行為）與 07（實際門檻 vs 最佳門檻）
都要用同一套方式把參數向量 th 拆開、算出每顆球的實際門檻，所以集中在這裡。
15（前後半季、全流程 bootstrap、σ 機制檢查）在子樣本上重估同一個模型，也用這裡的 Probit。

模型（分守備方 def／打擊方 off 各自估計）
  m   = 真實誤判幅度（英吋，> 0 表示原判錯誤）
  球員看到 m̃ = m + σ_e·ε，ε ~ N(0,1)，σ_e 依最近的好球帶邊（上緣／下緣／左右）不同
  若 m̃ > c 則挑戰，但只有比例 λ 的機會會被「考慮」（注意力）
  → P(挑戰) = λ · Φ((m − c) / σ_e)
  c = β_cell（局數區段 × 剩餘次數）＋ γ·(log G − 平均) ＋ δ·球數虛擬變數 ＋ α_player
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from scipy.stats import norm

from src.config import (
    EDGES,
    G_FLOOR,
    IG_EDGES,
    IG_LAB,
    M_MAX_IN,
    POST_GRID_ARANGE,
    PRIOR_CLIP,
    PRIOR_EDGES_ARANGE,
    TAU_PLAYER_IN,
)
from src.zone import misjudgment, nearest_edge

#: 球數虛擬變數：一好球、兩好球、三壞球
N_COUNT_DUMMIES: int = 3
N_EDGES: int = len(EDGES)


def inning_group(inning: pd.Series) -> pd.Series:
    """局數 → 局數區段字串（"1-3"、"4-6"、"7-8"、"9"、"10+"）。"""
    return pd.cut(inning, IG_EDGES, labels=IG_LAB).astype(str)


def count_dummies(df: pd.DataFrame) -> np.ndarray:
    """球數虛擬變數矩陣 [一好球, 兩好球, 三壞球]（投球前球數）。

    放進門檻是為了吸收 G 之外的球數慣性，例如打者多半只在兩好球時挑戰。
    """
    return np.column_stack([df.strikes_pre.eq(1), df.strikes_pre.eq(2), df.balls_pre.eq(3)]).astype(float)


def log_g(g: pd.Series) -> pd.Series:
    """log G，G 先截在 G_FLOOR 以上（避免 log 0）。"""
    return np.log(g.clip(lower=G_FLOOR))


def unpack_theta(th: np.ndarray, nc: int) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray, np.ndarray]:
    """把 05 的參數向量拆成 (β, γ, logσ, logitλ, δ, α)。

    排列順序：β（nc 個狀態格）、γ、logσ（3 個邊）、logitλ、δ（3 個球數）、α（球員）。
    """
    beta = th[:nc]
    gam = th[nc]
    ls = th[nc + 1 : nc + 1 + N_EDGES]
    ll = th[nc + 1 + N_EDGES]
    delta = th[nc + 2 + N_EDGES : nc + 2 + N_EDGES + N_COUNT_DUMMIES]
    alpha = th[nc + 2 + N_EDGES + N_COUNT_DUMMIES :]
    return beta, gam, ls, ll, delta, alpha


def logistic(x: float | np.ndarray) -> float | np.ndarray:
    """logit 的反函數。"""
    return 1 / (1 + np.exp(-x))


@dataclass
class SideParams:
    """perception.pkl 中一方（"off" 或 "def"）的參數，已拆好方便使用。"""

    cells: list[str]
    players: np.ndarray
    lg_mean: float
    beta: np.ndarray
    gam: float
    log_sigma: np.ndarray
    logit_lam: float
    delta: np.ndarray
    alpha: np.ndarray

    @classmethod
    def from_pickle(cls, side_dict: dict) -> SideParams:
        """由 perception.pkl 的 perc[side] 建立。"""
        cells = side_dict["cells"]
        beta, gam, ls, ll, delta, alpha = unpack_theta(side_dict["th"], len(cells))
        return cls(cells, side_dict["players"], side_dict["lg_mean"], beta, gam, ls, ll, delta, alpha)

    @property
    def lam(self) -> float:
        """注意力 λ。"""
        return 1 / (1 + np.exp(-self.logit_lam))

    @property
    def sigma(self) -> np.ndarray:
        """三個邊的感知誤差 σ（英吋）。"""
        return np.exp(self.log_sigma)

    def cell_index(self, ig: np.ndarray, k: np.ndarray | int) -> np.ndarray:
        """狀態格 "局數區段|k剩餘次數" 的索引，不存在的格回傳 −1。"""
        cmap = {c: i for i, c in enumerate(self.cells)}
        if np.ndim(k) == 0:
            return np.array([cmap.get(f"{g}|k{k}", -1) for g in ig])
        return np.array([cmap.get(f"{g}|k{x}", -1) for g, x in zip(ig, k, strict=False)])

    def player_effect(self, player: np.ndarray) -> np.ndarray:
        """球員效果 α，估計樣本中沒出現的球員給 0。"""
        pidx = np.clip(np.searchsorted(self.players, player), 0, len(self.players) - 1)
        return np.where(self.players[pidx] == player, self.alpha[pidx], 0.0)


_DEFAULT_GRID: np.ndarray = np.arange(*POST_GRID_ARANGE)


def posterior_table(
    m_prior: np.ndarray,
    sigma: float,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """主觀機率對照表 p̃(m̃) = P(m > 0 | m̃)。

    先驗為實際機會中 m 的分布（0.05 英吋直方圖，|m| 截在 30 英吋內），
    觀察值 m̃ = m + σ·ε。對每個網格點 m̃，以貝氏定理算原判錯誤（m > 0）的後驗機率。
    """
    if grid is None:
        grid = _DEFAULT_GRID  # 共用同一個陣列物件：pickle 時只存一份（與原版 perception.pkl 位元相同）
    edges = np.arange(*PRIOR_EDGES_ARANGE)
    h, _ = np.histogram(np.clip(m_prior, -PRIOR_CLIP, PRIOR_CLIP), edges)
    mids = (edges[:-1] + edges[1:]) / 2
    w = norm.pdf((grid[:, None] - mids[None, :]) / sigma) * h[None, :]
    post = (w * (mids > 0)).sum(1) / w.sum(1)
    return grid, post


# ---------------------------------------------------------------------------
# 挑戰機會樣本與估計（05、15 共用）
# ---------------------------------------------------------------------------
#: 起始值：門檻 2 英吋、σ 1.5 英吋、logit λ = 1（λ ≈ 0.73），其餘 0
TH0_C, TH0_SIGMA, TH0_LOGIT_LAM = 2.0, 1.5, 1.0


def opportunity_frame(calls: pd.DataFrame) -> pd.DataFrame:
    """挑戰機會樣本：挑戰方還有挑戰可用（rem_eligible > 0）的判決球，加上感知模型需要的欄位。

    m（誤判幅度）、edge（最近的好球帶邊）、sideflag（off 打擊方／def 守備方）、ig（局數區段）、
    cell（局數區段 × 剩餘次數）、player（打者或捕手）、logG。
    """
    o = calls[calls.rem_eligible > 0].copy()
    o["m"] = misjudgment(o.orig_strike, o.signed_dist_in)
    o["edge"] = nearest_edge(o.plate_x, o.plate_z, o.sz_top, o.sz_bot)
    o["sideflag"] = np.where(o.orig_strike, "off", "def")
    o["ig"] = inning_group(o.inning)
    o["cell"] = o.ig + "|k" + o.rem_eligible.clip(upper=2).astype(str)
    o["player"] = np.where(o.orig_strike, o.batter, o.fielder_2)
    o["logG"] = log_g(o.G)
    return o


class Probit:
    """λ·Φ((m − c)/σ_e) 的最大概似估計（含球員隨機效果的 ridge 懲罰），提供解析梯度。

    tau：球員效果 α 的 ridge 強度（α ~ N(0, τ²)，英吋）。05 用 TAU_PLAYER_IN；15 sigma_mech 會改變它。
    """

    def __init__(self, d: pd.DataFrame, tau: float = TAU_PLAYER_IN) -> None:
        self.tau = tau
        self.cells = sorted(d.cell.unique())
        self.ci = d.cell.map({c: i for i, c in enumerate(self.cells)}).values
        self.ei = d.edge.map({e: i for i, e in enumerate(EDGES)}).values
        self.players = np.sort(d.player.unique())
        self.pi = np.searchsorted(self.players, d.player.values)
        self.m = d.m.values
        self.y = d.challenged.values.astype(float)
        # log G 置中，讓 β 解讀為「平均 G 下」的門檻
        self.lg_mean = d.logG.mean()
        self.lg = d.logG.values - self.lg_mean
        # 球數虛擬變數：一好球、兩好球、三壞球（超出 G 之外的球數慣性，例如打者多半只在兩好球時挑戰）
        self.Z = count_dummies(d)
        self.nz = self.Z.shape[1]
        self.nc, self.ne, self.np_ = len(self.cells), len(EDGES), len(self.players)

    def unpack(self, th: np.ndarray) -> tuple:
        """參數向量 → (β, γ, logσ, logitλ, δ, α)。"""
        return unpack_theta(th, self.nc)

    def nll(self, th: np.ndarray) -> tuple[float, np.ndarray]:
        """負對數概似（含 α 的 ridge 懲罰）與其梯度。"""
        beta, gam, ls, ll, delta, alpha = self.unpack(th)
        sig = np.exp(ls)[self.ei]
        lam = 1 / (1 + np.exp(-ll))
        c = beta[self.ci] + gam * self.lg + self.Z @ delta + alpha[self.pi]
        z = (self.m - c) / sig
        Phi = norm.cdf(z)
        phi = norm.pdf(z)
        p = np.clip(lam * Phi, 1e-12, 1 - 1e-12)
        y = self.y
        ll_ = y * np.log(p) + (1 - y) * np.log1p(-p)
        # 鏈鎖律：ℓ → p → z → (c, σ)
        dp = y / p - (1 - y) / (1 - p)  # dℓ/dp
        dz = dp * lam * phi  # dℓ/dz
        g_c = -dz / sig  # dℓ/dc
        g_beta = np.bincount(self.ci, g_c, self.nc)
        g_gam = (g_c * self.lg).sum()
        g_ls = np.bincount(self.ei, -dz * z, self.ne)  # dz/dlogσ = −z
        g_ll = (dp * Phi * lam * (1 - lam)).sum()
        g_delta = self.Z.T @ g_c
        g_alpha = np.bincount(self.pi, g_c, self.np_) - alpha / self.tau**2
        f = -(ll_.sum() - 0.5 * (alpha**2).sum() / self.tau**2)
        g = -np.concatenate([g_beta, [g_gam], g_ls, [g_ll], g_delta, g_alpha])
        return f, g

    def fit(self) -> OptimizeResult:
        """以 L-BFGS-B 估計（解析梯度）。"""
        th0 = np.concatenate(
            [
                np.full(self.nc, TH0_C),
                [0.0],
                np.log([TH0_SIGMA] * 3),
                [TH0_LOGIT_LAM],
                np.zeros(self.nz),
                np.zeros(self.np_),
            ]
        )
        r = minimize(self.nll, th0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 20000})
        self.res, self.th = r, r.x
        return r

    def core_se(self, h: float = 1e-4) -> np.ndarray:
        """核心參數（β、γ、logσ、logitλ、δ）的標準誤：固定 α，對梯度做中央差分得 Hessian。"""
        k = self.nc + 1 + self.ne + 1 + self.nz
        H = np.zeros((k, k))
        for j in range(k):
            e = np.zeros_like(self.th)
            e[j] = h
            H[:, j] = (self.nll(self.th + e)[1][:k] - self.nll(self.th - e)[1][:k]) / (2 * h)
        H = (H + H.T) / 2
        return np.sqrt(np.diag(np.linalg.inv(H)))

    def predict(self, th: np.ndarray | None = None) -> np.ndarray:
        """每個機會的預測挑戰機率 λ·Φ((m − c)/σ)。"""
        beta, gam, ls, ll, delta, alpha = self.unpack(self.th if th is None else th)
        sig = np.exp(ls)[self.ei]
        lam = 1 / (1 + np.exp(-ll))
        c = beta[self.ci] + gam * self.lg + self.Z @ delta + alpha[self.pi]
        return lam * norm.cdf((self.m - c) / sig)


def fit_perception(calls: pd.DataFrame) -> dict:
    """在指定的判決球（子）樣本上估計感知模型，回傳與 perception.pkl 同格式的 dict。

    比 perception.pkl 多三個欄位，供 15 比較子樣本：alpha（球員效果）、n_opp（每位球員的機會數）、beta（各狀態格門檻）。
    calls 需有 04 gain 的 G 欄。
    """
    o = opportunity_frame(calls)
    out = {}
    for side in ("def", "off"):
        d_all = o[o.sideflag == side]
        d = d_all[d_all.m.abs() <= M_MAX_IN].copy()
        mod = Probit(d)
        mod.fit()
        beta, gam, ls, ll, delta, alpha = mod.unpack(mod.th)
        sig = np.exp(ls)
        tabs = {e: posterior_table(d_all[d_all.edge == e].m.values, sig[i]) for i, e in enumerate(EDGES)}
        out[side] = {
            "th": mod.th,
            "cells": mod.cells,
            "players": mod.players,
            "lg_mean": mod.lg_mean,
            "sigma": dict(zip(EDGES, sig, strict=False)),
            "lambda": float(1 / (1 + np.exp(-ll))),
            "gamma": gam,
            "delta": delta,
            "post": tabs,
            "alpha": pd.Series(alpha, index=mod.players),
            "n_opp": d.groupby("player").size(),
            "beta": pd.Series(beta, index=mod.cells),
        }
    return out
