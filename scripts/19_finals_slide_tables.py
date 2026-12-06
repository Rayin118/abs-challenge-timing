"""19_finals_slide_tables.py：決賽簡報用到、但前面步驟沒有直接輸出的三張表。

目的
    決賽簡報的口訣（第 19 頁）與附錄問答用到逐局最佳門檻、例外情況的門檻，以及互動用的 G 明細表。
    這些數字都由 06 的節點表、04 的判決球表直接整理，不重估任何模型。
對應簡報（決賽版）
    附錄「逐局最佳門檻」：finals_inning_thresholds.csv（還有 2 次時，捕手第 1 局 48%、第 6 局 35%、第 9 局 13%）
    附錄「例外也對得上」：finals_exception_thresholds.csv（兩好球、三壞球、滿壘時門檻約減半：50% → 26%、36% → 17%）
    第 7 頁的六個情境（G）：finals_G_4d.csv、finals_G_4d.json（局數 × 球數 × 比分差 × 壘況的平均 G）
定義
    p* = C ÷ (G + C)，C 取當下剩餘次數（手上 1 次用 C1、2 次用 C2），樣本為挑戰機會中 |m| ≤ 6 英吋的節點
    （與 05 感知模型的估計樣本相同），每格取中位數。延長賽（第 10 局起）併成一格。
    例外 = 兩好球、三壞球或滿壘。局數分成口訣的三段：1–5 局、6–8 局、9 局以後。
    G 明細：挑戰機會（rem_eligible > 0）的平均 G（勝率百分點），比分差（打擊方觀點）截在 ±4。
輸入
    data/processed/nodes_opt.parquet（06）、calls_2026_G.parquet（04 gain）
輸出
    outputs/tables/finals_inning_thresholds.csv、finals_exception_thresholds.csv、finals_G_4d.csv、finals_G_4d.json
執行
    python scripts/19_finals_slide_tables.py     # 約 10 秒
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CALLS_G, EXTRA_INNING, M_MAX_IN, NODES_OPT, TAB  # noqa: E402

#: 口訣的三段（局數上界）：1–5 局保守、6–8 局中立、9 局以後積極
MOTTO_BINS = [0, 5, 8, 99]
MOTTO_LABELS = ["1-5", "6-8", "9+"]
#: G 明細表的局數分組（"X" = 延長賽）與比分差截斷
G4D_SCORE_CLIP = 4
BASES_LOADED = 7


def threshold_nodes() -> pd.DataFrame:
    """06 的節點中，手上還有 1 或 2 次挑戰、|m| ≤ 6 英吋者，加上當下的 p* 與局數（延長併成 10）。"""
    n = pd.read_parquet(NODES_OPT)
    n = n[n.rem_eligible.isin([1, 2]) & (n.m.abs() <= M_MAX_IN)].copy()
    C = np.where(n.rem_eligible.eq(2), n.C2, n.C1)
    n["pstar"] = C / (n.G + C)
    n["inn"] = np.minimum(n.inning, EXTRA_INNING)
    n["exception"] = n.strikes_pre.eq(2) | n.balls_pre.eq(3) | n.bases.eq(BASES_LOADED)
    n["motto"] = pd.cut(n.inn, MOTTO_BINS, labels=MOTTO_LABELS).astype(str)
    return n


def inning_thresholds(n: pd.DataFrame) -> None:
    """逐局最佳門檻（p* 中位數，%）：剩餘次數 × 打守 × 局數。"""
    t = n.groupby(["rem_eligible", "side", "inn"]).pstar.median().mul(100).unstack("inn")
    t.columns = [f"inning_{c}" if c < EXTRA_INNING else "inning_10plus" for c in t.columns]
    t.reset_index().to_csv(TAB / "finals_inning_thresholds.csv", index=False)
    print(t.round(0).to_string())


def exception_thresholds(n: pd.DataFrame) -> None:
    """口訣三段 × 一般／例外（兩好球、三壞球、滿壘）的 p* 中位數（%）。"""
    t = n.groupby(["rem_eligible", "motto", "exception"]).pstar.median().mul(100).unstack("exception")
    t.columns = ["general" if not c else "exception" for c in t.columns]
    t["ratio"] = t.exception / t.general
    t.reset_index().to_csv(TAB / "finals_exception_thresholds.csv", index=False)
    print(t.round(1).to_string())


def g_detail() -> None:
    """平均 G（勝率百分點）：局數分組 × 球數 × 比分差（±4）× 壘況，CSV 與簡報互動用的 JSON。"""
    d = pd.read_parquet(
        CALLS_G, columns=["inning", "balls_pre", "strikes_pre", "score_diff_bat", "bases", "G", "rem_eligible"]
    )
    d = d[d.rem_eligible > 0].copy()
    inn = d.inning
    d["ig"] = np.select([inn <= 3, inn <= 6, inn <= 8, inn == 9], ["1-3", "4-6", "7-8", "9"], "X")
    d["cnt"] = d.balls_pre.astype(str) + "-" + d.strikes_pre.astype(str)
    d["sd"] = d.score_diff_bat.clip(-G4D_SCORE_CLIP, G4D_SCORE_CLIP).astype(int)
    d["G_pp"] = d.G * 100
    t = d.groupby(["ig", "cnt", "sd", "bases"]).G_pp.agg(["mean", "size"]).reset_index()
    t.to_csv(TAB / "finals_G_4d.csv", index=False)
    js = {f"{r.ig}|{r.cnt}|{r.sd}|{r.bases}": [round(r["mean"], 2), int(r["size"])] for _, r in t.iterrows()}
    (TAB / "finals_G_4d.json").write_text(json.dumps(js, separators=(",", ":")))
    print(f"G 明細：{len(t):,} 格，{int(t['size'].sum()):,} 個挑戰機會")


def main() -> None:
    """輸出三張表。"""
    n = threshold_nodes()
    inning_thresholds(n)
    exception_thresholds(n)
    g_detail()


if __name__ == "__main__":
    main()
