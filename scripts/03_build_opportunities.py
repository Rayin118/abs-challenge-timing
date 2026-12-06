"""03_build_opportunities.py：合併 Statcast、重建 ABS 好球帶、算每顆判決球的挑戰機會。

目的
    把 API 的挑戰紀錄（02）和 Statcast 的位置、比賽狀態逐球合併，
    用 Statcast 位置重建 ABS 好球帶，判斷每顆判決球原判是否錯誤，並算出當下雙方剩幾次挑戰。
研究步驟
    資料清洗（合併錯位修正、球數）＋ 好球帶重判。
輸入
    data/processed/pitches_2026.parquet（02）
    data/raw/statcast/statcast_2026_*.parquet（00_fetch_statcast.py 下載）
輸出
    data/processed/calls_2026.parquet（只含判決球：called strike／ball，04 gain 使用）
執行
    python scripts/03_build_opportunities.py   # 約 5 秒

合併、重判、剩餘挑戰的程式在 src/calls.py（17 用同一套建立季後賽的判決球表），規則說明也在那裡。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calls import STATCAST_COLS, build_calls  # noqa: E402
from src.config import CALLS, PITCHES  # noqa: E402
from src.data_io import load_statcast  # noqa: E402


def main() -> None:
    """合併、重判、計算挑戰機會，寫出 calls_2026.parquet。"""
    df = build_calls(pd.read_parquet(PITCHES), load_statcast(STATCAST_COLS))
    df.to_parquet(CALLS, index=False)


if __name__ == "__main__":
    main()
