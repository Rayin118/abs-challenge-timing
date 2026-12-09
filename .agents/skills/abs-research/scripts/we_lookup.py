"""查勝率表、算一顆球的改判收益 G（模型一）。

用法（在 repo 根目錄執行）：
    python .agents/skills/abs-research/scripts/we_lookup.py \
        --inning 7 --half top --outs 1 --bases 1 --home-diff 0 --count 0-2

參數：
    --inning     局數，10 以上都當延長賽
    --half       top（上半，客隊打擊）或 bottom（下半，主隊打擊）
    --outs       出局數 0–2
    --bases      壘上跑者，寫有人的壘：0＝沒人、1、2、3、12、13、23、123
    --home-diff  主隊得分 − 客隊得分（上表的「比分差」）
    --count      投這球之前的球數，例如 0-2、3-2

輸出：打擊方在這個球數的勝率、判壞球後、判好球後的勝率，以及 G。
需要 data/processed/we_model.pkl（不在 repo 裡，先跑 run_all.sh 或 notebook 產生）。
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from src.config import PROC  # noqa: E402
from src.we import CIDX, outcome_index  # noqa: E402

BASE_BIT = {"1": 1, "2": 2, "3": 4}
K_NAME = {12: "三振", 13: "保送"}


def parse_bases(s: str) -> int:
    s = s.replace(",", "").strip()
    if s in ("", "0"):
        return 0
    return sum(BASE_BIT[c] for c in set(s))


def k_label(k: int) -> str:
    if k in K_NAME:
        return K_NAME[k]
    return next(f"{b}-{s}" for (b, s), v in CIDX.items() if v == k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inning", type=int, required=True)
    ap.add_argument("--half", choices=["top", "bottom"], required=True)
    ap.add_argument("--outs", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument("--bases", default="0")
    ap.add_argument("--home-diff", type=int, required=True)
    ap.add_argument("--count", required=True)
    a = ap.parse_args()

    path = PROC / "we_model.pkl"
    if not path.exists():
        sys.exit(f"找不到 {path}。這個檔案不在 repo 裡，請先跑 run_all.sh 或 notebook 產生 data/processed/。")
    model = pickle.load(open(path, "rb"))

    balls, strikes = (int(x) for x in a.count.split("-"))
    half = 1 if a.half == "bottom" else 0
    bases = parse_bases(a.bases)
    k_now = CIDX[(balls, strikes)]
    kb, ks = (int(x) for x in outcome_index(balls, strikes))

    def bat(k: int) -> float:
        w = float(model.lookup(a.inning, half, a.outs, bases, a.home_diff, k))
        return w if half == 1 else 1 - w

    now, wb, ws = bat(k_now), bat(kb), bat(ks)
    side = "主隊" if half == 1 else "客隊"
    print(f"打擊方：{side}")
    print(f"球數 {a.count} 的勝率：{now:.4f}")
    print(f"判壞球 → {k_label(kb)}：{wb:.4f}")
    print(f"判好球 → {k_label(ks)}：{ws:.4f}")
    print(f"G ＝ {wb:.4f} − {ws:.4f} ＝ {wb - ws:.4f}（{100 * (wb - ws):.2f} 個百分點）")


if __name__ == "__main__":
    main()
