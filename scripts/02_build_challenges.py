"""02_build_challenges.py：把完整 playByPlay 攤平成「每一球」表，標記 ABS 挑戰（reviewType = MJ）。

目的
    從 MLB Stats API 的 feed 取出每一球的判決、球數、挑戰紀錄（誰挑戰、是否改判）。
研究步驟
    資料清洗：挑戰紀錄。
輸入
    data/raw/feed/2026/*.json.gz（01 下載）
輸出
    data/processed/pitches_2026.parquet（每一球一列，03 使用）
執行
    python scripts/02_build_challenges.py      # 約 20 秒（4 個行程平行）
    解析程式（挑戰標記的兩個位置、原判的推算）在 src/feed.py，17 用同一套解析季後賽。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PITCHES, feed_dir  # noqa: E402
from src.feed import add_roles_and_calls, parse  # noqa: E402

N_WORKERS = 4


def main() -> None:
    """平行解析全部 feed，寫出 pitches_2026.parquet。"""
    files = sorted(feed_dir().glob("*.json.gz"))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        rows = [r for part in ex.map(parse, files, chunksize=20) for r in part]
    df = add_roles_and_calls(pd.DataFrame(rows))
    PITCHES.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PITCHES, index=False)
    print(f"{len(files)} 場、{len(df):,} 球 → {PITCHES}")


if __name__ == "__main__":
    main()
