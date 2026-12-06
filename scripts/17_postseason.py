"""17_postseason.py：季後賽前瞻檢驗。例行賽的所有模型完全凍結，套到沒用過的 2026 季後賽。

目的
    初審評語建議「前瞻檢驗約一勝的增益」。季後賽是模型完全沒看過的比賽（強隊、壓力不同），
    用它檢驗：(1) 例行賽的判斷誤差模型能不能預測季後賽的挑戰行為；(2) 照例行賽的門檻卡做，能多拿多少；
    (3) 季後賽球隊的門檻有沒有改變。
凍結的東西（一個參數都不重估）
    勝率模型 we_model.pkl → G；感知模型 perception.pkl → σ、λ、門檻 t、球員效果 α、主觀機率表；
    例行賽動態規劃的 Ĉ（狀態格對照表）→ 門檻 p*。
輸入
    data/raw/feed/2026_post/*.json.gz、data/raw/statcast_post/statcast_2026_post.parquet（16 下載）
    data/processed/we_model.pkl、perception.pkl、calls_2026_G.parquet
輸出
    --part build    data/processed/pitches_2026_post.parquet、calls_2026_post.parquet、calls_2026_post_G.parquet
    --part analyze  outputs/tables/post_behavior.csv、post_behavior_bins.csv、post_shift.csv、post_gain.csv、
                    post_desc.csv
對應簡報（決賽版）
    第 16 頁右半：預測 190.7 次挑戰、實際 191 次；照門檻卡多 0.93 勝（0.17～1.67）
    附錄「季後賽門檻幾乎沒變」：post_shift.csv（Δ = 0.01 英吋）
執行
    python scripts/17_postseason.py --part build     # 約 10 秒
    python scripts/17_postseason.py --part analyze   # 約 2 分鐘（含例行賽的動態規劃）
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calls import STATCAST_COLS, build_calls  # noqa: E402
from src.config import (  # noqa: E402
    C_INIT_WP,
    CALLS_G,
    CALLS_POST,
    CALLS_POST_G,
    FEED_POST,
    ITERS_MAIN,
    M_MAX_IN,
    N_POST_BOOT,
    PERCEPTION,
    PITCHES_POST,
    POLICY_VALUES,
    SEASON_GAMES,
    SEED_POST_BOOT,
    STATCAST_POST,
    TAB,
    WE_MODEL,
)
from src.data_io import load_pickle  # noqa: E402
from src.feed import add_roles_and_calls, parse  # noqa: E402
from src.option_value import (  # noqa: E402
    Seq,
    build_sequences,
    cell_tables,
    modeled_actual_q,
    pstar_from_tables,
    q_from_cutoff,
    run_policy,
)
from src.perception import SideParams, count_dummies, inning_group, log_g  # noqa: E402
from src.we import win_gain  # noqa: E402
from src.zone import edge_index, misjudgment, nearest_edge  # noqa: E402

#: 適配檢查用的 m 分箱（英吋）
M_BINS = [-6, -1, 0, 1, 2, 3, 6]
#: 門檻平移 Δ 的搜尋範圍與概似比區間的網格（英吋）
SHIFT_BOUNDS = (-4, 4)
SHIFT_GRID_HALF_WIDTH, SHIFT_GRID_N = 3, 241
#: 概似比 95% 區間：−2ΔlogL ≤ χ²(1) 的 0.95 分位數
LR_CRIT_95 = 3.84


# ---------------------------------------------------------------------------
# build：沿用 02、03、04 gain 的程式，只換輸入輸出路徑
# ---------------------------------------------------------------------------
def build() -> None:
    """季後賽的逐球表 → 判決球表（含重判、剩餘挑戰）→ G（用例行賽的勝率模型）。

    和例行賽的 02、03、04 gain 用同一套程式（src/feed.py、src/calls.py、src/we.py），只換輸入輸出。
    """
    files = sorted(FEED_POST.glob("*.json.gz"))
    rows = [r for f in files for r in parse(f)]  # 季後賽只有約 40 場，不必平行
    pf = add_roles_and_calls(pd.DataFrame(rows))
    pf.to_parquet(PITCHES_POST, index=False)
    print(f"{len(files)} 場、{len(pf):,} 球、挑戰 {int(pf.challenged.sum())} 次 → {PITCHES_POST.name}")

    calls = build_calls(pd.read_parquet(PITCHES_POST), pd.read_parquet(STATCAST_POST, columns=STATCAST_COLS))
    calls.to_parquet(CALLS_POST, index=False)

    we = load_pickle(WE_MODEL)
    calls = pd.read_parquet(CALLS_POST)
    g = win_gain(we, calls)
    g.to_parquet(CALLS_POST_G, index=False)
    c = g[g.challenged & g.merge_ok]
    print(f"季後賽判決球 {len(g):,}，被挑戰且合併成功 {len(c)}，改判 {int(c.overturned.astype(bool).sum())}")


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------
def opportunities(calls: pd.DataFrame) -> pd.DataFrame:
    """挑戰機會（和 05 相同的定義：挑戰方還有次數、|m| ≤ 6 英吋、合併品質良好）。"""
    o = calls[(calls.rem_eligible > 0) & calls.merge_ok].copy()
    o["m"] = misjudgment(o.orig_strike, o.signed_dist_in)
    o["edge"] = nearest_edge(o.plate_x, o.plate_z, o.sz_top, o.sz_bot)
    o["side"] = np.where(o.orig_strike, "off", "def")
    o["ig"] = inning_group(o.inning).values
    o["k"] = o.rem_eligible.clip(upper=2)
    o["player"] = np.where(o.orig_strike, o.batter, o.fielder_2)
    return o[o.m.abs() <= M_MAX_IN].copy()


def predict(o: pd.DataFrame, perc: dict, shift: float = 0.0) -> np.ndarray:
    """例行賽的感知模型對每個機會預測的挑戰機率 λ·Φ((m − t − shift)/σ)。"""
    p = np.zeros(len(o))
    lg = log_g(o.G).values
    Z = count_dummies(o)
    for s in ("off", "def"):
        P = SideParams.from_pickle(perc[s])
        msk = (o.side == s).values
        if not msk.any():
            continue
        ci = P.cell_index(o.ig.values[msk], o.k.values[msk])
        b = np.where(ci >= 0, P.beta[np.clip(ci, 0, None)], np.nan)
        t = b + P.gam * (lg[msk] - P.lg_mean) + Z[msk] @ P.delta + P.player_effect(o.player.values[msk])
        sig = P.sigma[edge_index(o.edge[msk])]
        p[msk] = P.lam * norm.cdf((o.m.values[msk] - t - shift) / sig)
    return p


def behavior(o: pd.DataFrame, perc: dict) -> None:
    """(1) 預測 vs 實際：挑戰次數、成功次數；依打守、依 m 分組。(3) 門檻平移 Δ 的最大概似估計。"""
    o = o.copy()
    o["p"] = predict(o, perc)
    o["y"] = o.challenged.astype(float)
    o["win"] = (o.m > 0).astype(float)
    rows = []
    for lab, d in (("all", o), ("def", o[o.side == "def"]), ("off", o[o.side == "off"])):
        e, v = d.p.sum(), (d.p * (1 - d.p)).sum()
        es = (d.p * d.win).sum()
        vs = (d.p * d.win * (1 - d.p * d.win)).sum()
        rows.append(
            {
                "group": lab, "n_opp": len(d),
                "pred_chal": e, "obs_chal": d.y.sum(), "z_chal": (d.y.sum() - e) / np.sqrt(v),
                "pred_succ": es, "obs_succ": (d.y * d.win).sum(), "z_succ": ((d.y * d.win).sum() - es) / np.sqrt(vs),
                "pred_rate": es / e, "obs_rate": (d.y * d.win).sum() / d.y.sum(),
            }
        )  # fmt: skip
    b = pd.DataFrame(rows)
    b.to_csv(TAB / "post_behavior.csv", index=False)
    print(b.round(3).to_string())
    o["mb"] = pd.cut(o.m, M_BINS).astype(str)
    bins = (
        o.groupby(["side", "mb"])
        .agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"), obs_n=("y", "sum"))
        .reset_index()
    )
    bins.to_csv(TAB / "post_behavior_bins.csv", index=False)
    print(bins.round(3).to_string())

    # 門檻平移：只估一個 Δ（英吋），其他參數全部固定；Δ < 0 代表季後賽比例行賽積極
    out = []
    for lab, d in (("all", o), ("def", o[o.side == "def"]), ("off", o[o.side == "off"])):
        y = d.y.values

        def nll(dl, d=d, y=y):
            p = np.clip(predict(d, perc, dl), 1e-12, 1 - 1e-12)
            return -(y * np.log(p) + (1 - y) * np.log1p(-p)).sum()

        r = minimize_scalar(nll, bounds=SHIFT_BOUNDS, method="bounded")
        f0 = nll(r.x)
        # 概似比 95% 區間（−2ΔlogL ≤ 3.84）
        grid = np.linspace(r.x - SHIFT_GRID_HALF_WIDTH, r.x + SHIFT_GRID_HALF_WIDTH, SHIFT_GRID_N)
        ok = grid[[2 * (nll(g) - f0) <= LR_CRIT_95 for g in grid]]
        out.append({"group": lab, "delta_in": r.x, "lo": ok.min(), "hi": ok.max(), "lr_vs_0": 2 * (nll(0.0) - f0)})
    sh = pd.DataFrame(out)
    sh.to_csv(TAB / "post_shift.csv", index=False)
    print(sh.round(3).to_string())


def gain(perc: dict) -> None:
    """(2) 例行賽的門檻（Ĉ 對照表、主觀機率表）原封不動用在季後賽，和實際比。評估也用例行賽的 σ。"""
    t0 = time.time()
    d_reg = build_sequences(pd.read_parquet(CALLS_G))
    s_reg = Seq(d_reg, perc)
    init = np.where(s_reg.valid, C_INIT_WP, 0.0)
    tabs = {}
    for name, lam_on in (("opt", False), ("opt_lam", True)):
        r = run_policy(s_reg, init.copy(), init.copy(), lam_on=lam_on, iters=ITERS_MAIN, verbose=False)
        tabs[name] = cell_tables(s_reg, r["Fn"])
    print(f"例行賽動態規劃完成 {time.time() - t0:.0f}s")
    del s_reg, d_reg

    d = build_sequences(pd.read_parquet(CALLS_POST_G))
    s = Seq(d, perc)
    vals = {"actual": s._mat(d.actual_gain.values).sum(1)}
    for name, lam_on in (("opt", False), ("opt_lam", True)):
        ps1, ps2 = pstar_from_tables(tabs[name], d, s)
        q1, q2 = q_from_cutoff(s, s.cutoff(ps1), lam_on), q_from_cutoff(s, s.cutoff(ps2), lam_on)
        vals[name] = s.backward(q1, q2)[0][2][:, 0]
    q1a, q2a = modeled_actual_q(d, s, perc)
    vals["actual_model"] = s.backward(q1a, q2a)[0][2][:, 0]
    vals["perfect"] = np.where(s.valid & (s.m > 0), s.G, 0).sum(1)
    tg = d.groupby(["game_pk", "team_home"], sort=False).size().index.get_level_values(0).values
    t = pd.DataFrame({"g": tg, **vals})
    by = t.groupby("g").sum()
    n_tg = len(t)
    rng = np.random.default_rng(SEED_POST_BOOT)
    picks = [rng.choice(len(by), len(by), replace=True) for _ in range(N_POST_BOOT)]
    rows = []
    for k in ["actual", "actual_model", "opt_lam", "opt", "perfect"]:
        v = by[k].values
        bt = np.array([v[p].sum() / n_tg for p in picks]) * 100
        rows.append(
            {
                "item": f"{k}_per_game_pp",
                "value": v.sum() / n_tg * 100,
                "lo": np.quantile(bt, 0.025),
                "hi": np.quantile(bt, 0.975),
            }
        )
    for k in ["opt", "opt_lam", "actual_model"]:
        dv = by[k].values - by.actual.values
        bt = np.array([dv[p].sum() / n_tg for p in picks])
        rows.append(
            {
                "item": f"{k}_minus_actual_per_162",
                "value": dv.sum() / n_tg * SEASON_GAMES,
                "lo": np.quantile(bt, 0.025) * SEASON_GAMES,
                "hi": np.quantile(bt, 0.975) * SEASON_GAMES,
            }
        )
    rows += [
        {"item": "team_games", "value": n_tg},
        {"item": "games", "value": len(by)},
        {"item": "nodes", "value": len(d)},
    ]
    # 例行賽同樣的量（每隊每場，百分點），方便對照
    pv = pd.read_parquet(POLICY_VALUES)
    for k in ["actual", "actual_model", "opt_lam", "opt"]:
        rows.append({"item": f"regular_{k}_per_game_pp", "value": pv[k].mean() * 100})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "post_gain.csv", index=False)
    print(out.round(3).to_string())


def describe(calls_post: pd.DataFrame) -> None:
    """不靠模型的描述：每隊每場挑戰次數、成功率、有挑戰可用時誤判被挑戰的比例，例行賽 vs 季後賽。"""
    reg = pd.read_parquet(
        CALLS_G, columns=["game_pk", "challenged", "overturned", "merge_ok", "rem_eligible", "missed", "inning"]
    )
    rows = []
    for lab, c in (("regular", reg), ("post", calls_post)):
        c = c[c.merge_ok]
        ch = c[c.challenged]
        ov = ch.overturned.astype("boolean").fillna(False)
        miss = c[(c.rem_eligible > 0) & c.missed]
        rows.append(
            {
                "sample": lab, "games": c.game_pk.nunique(), "calls": len(c), "challenges": len(ch),
                "chal_per_team_game": len(ch) / c.game_pk.nunique() / 2, "success_rate": ov.mean(),
                "missed_with_chal": len(miss), "share_missed_challenged": miss.challenged.mean(),
                "late_share_challenges": (ch.inning >= 7).mean(),
            }
        )  # fmt: skip
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "post_desc.csv", index=False)
    print(t.round(3).to_string())


def analyze() -> None:
    """跑三項檢驗與描述統計。"""
    perc = load_pickle(PERCEPTION)
    calls = pd.read_parquet(CALLS_POST_G)
    describe(calls)
    behavior(opportunities(calls), perc)
    gain(perc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="季後賽前瞻檢驗")
    ap.add_argument("--part", required=True, choices=["build", "analyze"])
    a = ap.parse_args()
    {"build": build, "analyze": analyze}[a.part]()
