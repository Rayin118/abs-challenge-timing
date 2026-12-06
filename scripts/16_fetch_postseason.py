"""16_fetch_postseason.py：下載 2026 季後賽的逐球資料（MLB Stats API playByPlay ＋ Baseball Savant Statcast）。

目的
    決賽前的「前瞻檢驗」：例行賽估好的模型與門檻卡完全凍結，拿到沒用過的季後賽比賽檢驗。
    這支程式只負責下載（需要網路，請在自己的電腦上跑），處理與分析由 17_postseason.py 負責。
輸入
    MLB Stats API：schedule（gameType = F 外卡、D 分區、L 聯盟冠軍、W 世界大賽）、game/{pk}/playByPlay
    Baseball Savant：statcast_search/csv（hfGT = 該場的 gameType）
輸出
    data/raw/feed/2026_post/{game_pk}.json.gz          完整 playByPlay（含 ABS 挑戰的 reviewDetails）
    data/raw/statcast_post/days/{date}_{type}.csv.gz     Savant 每日快取（已存在就跳過，可續傳）
    data/raw/statcast_post/statcast_2026_post.parquet    合併後的季後賽 Statcast
    data/raw/statcast_post/schedule_2026_post.csv        季後賽賽程（game_pk、日期、輪次）
執行
    python scripts/16_fetch_postseason.py            # 約 2–5 分鐘
    python scripts/16_fetch_postseason.py --check    # 只檢查已下載的檔案，不連網
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ABS_REVIEW_TYPE, FEED_POST, SCHEDULE_POST, SEASON, STATCAST_POST, STATCAST_POST_DIR  # noqa: E402

STATSAPI = "https://statsapi.mlb.com/api/v1"
SAVANT_CSV = "https://baseballsavant.mlb.com/statcast_search/csv"
GAME_TYPES = "F,D,L,W"  # 外卡、分區、聯盟冠軍、世界大賽
INTERVAL_S = {"feed": 0.3, "savant": 1.5}
SAVANT_ROW_LIMIT = 25_000


def make_session() -> requests.Session:
    """有自動重試（429、5xx）的連線。"""
    s = requests.Session()
    retry = Retry(
        total=6, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), respect_retry_after_header=True
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "DSbaseball-research/1.0", "Accept-Encoding": "gzip, deflate"})
    return s


def schedule(sess: requests.Session) -> pd.DataFrame:
    """季後賽已完賽的比賽清單。"""
    r = sess.get(f"{STATSAPI}/schedule", params={"sportId": 1, "season": SEASON, "gameType": GAME_TYPES}, timeout=120)
    r.raise_for_status()
    rows = []
    for d in r.json().get("dates", []):
        for g in d.get("games", []):
            st = g.get("status") or {}
            if st.get("codedGameState") == "F" or st.get("abstractGameState") == "Final":
                rows.append(
                    {
                        "game_pk": g["gamePk"],
                        "date": g.get("officialDate") or d.get("date"),
                        "game_type": g.get("gameType"),
                        "away": g["teams"]["away"]["team"]["name"],
                        "home": g["teams"]["home"]["team"]["name"],
                    }
                )
    df = pd.DataFrame(rows).drop_duplicates("game_pk", keep="last").sort_values(["date", "game_pk"])
    return df.reset_index(drop=True)


def fetch_feeds(sess: requests.Session, sch: pd.DataFrame) -> None:
    """逐場下載完整 playByPlay（已存在的跳過）。"""
    FEED_POST.mkdir(parents=True, exist_ok=True)
    todo = [pk for pk in sch.game_pk if not (FEED_POST / f"{pk}.json.gz").exists()]
    print(f"playByPlay：{len(sch)} 場，待下載 {len(todo)} 場", flush=True)
    for i, pk in enumerate(todo, 1):
        r = sess.get(f"{STATSAPI}/game/{pk}/playByPlay", timeout=60)
        r.raise_for_status()
        with gzip.open(FEED_POST / f"{pk}.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(r.json(), fh)
        time.sleep(INTERVAL_S["feed"])
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)


def savant_url(day: str, gtype: str) -> str:
    """Savant 單日、單一比賽類型的逐球 CSV 網址（和 00_fetch_statcast.py 的查詢參數相同，只換 hfGT）。"""
    params = {
        "all": "true", "type": "details", "player_type": "pitcher", "hfGT": f"{gtype}|", "hfSea": "",
        "game_date_gt": day, "game_date_lt": day, "min_pitches": "0", "min_results": "0",
        "group_by": "name", "sort_col": "pitches", "sort_order": "desc", "min_abs": "0",
    }  # fmt: skip
    return f"{SAVANT_CSV}?{urlencode(params)}"


def fetch_statcast(sess: requests.Session, sch: pd.DataFrame) -> None:
    """每個（日期, 比賽類型）抓一次，存成每日快取；回傳內容不是 CSV 就報錯，不寫快取。"""
    days = STATCAST_POST_DIR / "days"
    days.mkdir(parents=True, exist_ok=True)
    keys = sch[["date", "game_type"]].drop_duplicates().itertuples(index=False)
    keys = [(d, t) for d, t in keys]
    print(f"Statcast：{len(keys)} 個（日期, 輪次）", flush=True)
    for i, (d, t) in enumerate(keys, 1):
        out = days / f"{d}_{t}.csv.gz"
        if out.exists():
            continue
        r = sess.get(savant_url(d, t), timeout=180)
        r.raise_for_status()
        text = r.content.decode("utf-8-sig", errors="replace")
        if "pitch_type" not in text[:3000] or "<html" in text[:2000].lower():
            raise RuntimeError(f"{d} {t}：Savant 回傳的不是逐球 CSV（前 200 字：{text[:200]!r}）")
        n = len(pd.read_csv(io.StringIO(text), low_memory=False))
        if n >= SAVANT_ROW_LIMIT:
            raise RuntimeError(f"{d} {t}：達 {SAVANT_ROW_LIMIT} 列上限，可能被截斷")
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            fh.write(text)
        print(f"  {i}/{len(keys)} {d} {t}：{n:,} 球", flush=True)
        time.sleep(INTERVAL_S["savant"])


def consolidate(sch: pd.DataFrame) -> None:
    """合併每日快取，核對每一場都有 Statcast 與 playByPlay，並印出挑戰數。"""
    files = sorted((STATCAST_POST_DIR / "days").glob("*.csv.gz"))
    sc = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True) if files else pd.DataFrame()
    if not sc.empty:
        sc = sc.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
        sc["game_date"] = pd.to_datetime(sc.game_date)
        sc = sc.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
        sc.to_parquet(STATCAST_POST, index=False)
    sch.to_csv(SCHEDULE_POST, index=False)
    have_sc = set(sc.game_pk.unique()) if not sc.empty else set()
    have_feed = {int(p.name.split(".")[0]) for p in FEED_POST.glob("*.json.gz")}
    miss_sc = sorted(set(sch.game_pk) - have_sc)
    miss_feed = sorted(set(sch.game_pk) - have_feed)
    n_chal = 0
    for pk in sch.game_pk:
        p = FEED_POST / f"{pk}.json.gz"
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                js = json.load(fh)
            n_chal += sum(
                1
                for pl in js.get("allPlays", [])
                if (pl.get("reviewDetails") or {}).get("reviewType") == ABS_REVIEW_TYPE
            )
    print("\n===== 摘要 =====")
    print(sch.game_type.value_counts().rename({"F": "外卡", "D": "分區", "L": "聯盟冠軍", "W": "世界大賽"}).to_string())
    print(f"季後賽 {len(sch)} 場，Statcast {len(sc):,} 球，ABS 挑戰（play 層級）{n_chal} 次")
    print(f"缺 Statcast 的比賽：{miss_sc or '無'}")
    print(f"缺 playByPlay 的比賽：{miss_feed or '無'}")
    print("完成" if not miss_sc and not miss_feed else "有缺漏：重跑本程式即可續傳")


def main() -> None:
    """下載季後賽 playByPlay 與 Statcast，最後合併並核對。"""
    ap = argparse.ArgumentParser(description="下載 2026 季後賽逐球資料")
    ap.add_argument("--check", action="store_true", help="只檢查已下載的檔案，不連網")
    a = ap.parse_args()
    STATCAST_POST_DIR.mkdir(parents=True, exist_ok=True)
    if a.check:
        sch = pd.read_csv(SCHEDULE_POST)
    else:
        sess = make_session()
        sch = schedule(sess)
        print(f"季後賽已完賽 {len(sch)} 場（{sch.date.min()} ～ {sch.date.max()}）", flush=True)
        fetch_feeds(sess, sch)
        fetch_statcast(sess, sch)
    consolidate(sch)


if __name__ == "__main__":
    main()
