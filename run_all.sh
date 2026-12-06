#!/usr/bin/env bash
# ABS 挑戰研究：完整流程（00–19）
#
# 用法：
#   bash run_all.sh                 # 已有 data/raw 時，只跑分析 02–19（約 10–15 分鐘）
#   bash run_all.sh --with-fetch    # 先下載 Statcast（00）、playByPlay（01）與季後賽（16），約 40–60 分鐘
#   bash run_all.sh --with-boot     # 另外重跑 bootstrap（06：200 次、11：100 次、15 全流程：100 次），約 1.5 小時
#
# 已在別處下載過 Statcast：export ABS_STATCAST_DIR=/path/to/statcast 後再執行，可省略 00。
set -euo pipefail
cd "$(dirname "$0")"
CAF=""; command -v caffeinate >/dev/null 2>&1 && CAF="caffeinate -i"   # Mac：執行期間不休眠
PY="$CAF python"

if [[ " $* " == *" --with-fetch "* ]]; then
  $PY scripts/00_fetch_statcast.py
  $PY scripts/01_fetch_feed.py
fi
$PY scripts/02_build_challenges.py
$PY scripts/03_build_opportunities.py
for p in fit valid gain; do $PY scripts/04_win_expectancy.py --part $p; done
$PY scripts/05_perception.py
$PY scripts/06_option_value.py --iters 60
$PY scripts/06_option_value.py --sens
if [[ " $* " == *" --with-boot "* ]]; then
  for s in 0 25 50 75 100 125 150 175; do $PY scripts/06_option_value.py --boot $s 25; done
fi
for p in card h2 forward teams; do $PY scripts/07_analysis.py --part $p; done
$PY scripts/09_rd.py
for p in path state rd; do $PY scripts/10_count_checks.py --part $p; done
$PY scripts/11_runs_objective.py
if [[ " $* " == *" --with-boot "* ]]; then
  for s in 0 50; do $PY scripts/11_runs_objective.py --boot $s 50; done
  $PY scripts/11_runs_objective.py --summary
fi
$PY scripts/12_savant_check.py
$PY scripts/13_slide_extras.py
$PY scripts/08_figures.py
$PY scripts/14_slide_figures.py

# 決賽補充檢驗（15–19）
for p in sigma_mech sigma_grid split players; do $PY scripts/15_finals_checks.py --part $p; done
if [[ " $* " == *" --with-boot "* ]]; then
  for s in 0 10 20 30 40 50 60 70 80 90; do $PY scripts/15_finals_checks.py --fullboot $s 10; done
fi
$PY scripts/15_finals_checks.py --part fullboot_summary
[[ " $* " == *" --with-fetch "* ]] && $PY scripts/16_fetch_postseason.py
if [[ -f data/raw/statcast_post/statcast_2026_post.parquet ]]; then
  for p in build analyze; do $PY scripts/17_postseason.py --part $p; done
else
  echo "略過 17：沒有季後賽資料（先執行 python scripts/16_fetch_postseason.py）"
fi
$PY scripts/18_player_checks.py
$PY scripts/19_finals_slide_tables.py
echo "完成。打開 notebooks/reproduce_slides.ipynb 逐頁核對初賽簡報數字，決賽簡報的數字見 README。"
