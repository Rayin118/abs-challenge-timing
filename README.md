# ABS 挑戰時機研究（2026 MLB）

隊名：**志在參加**

2026 年 MLB 開始使用 ABS（自動好壞球系統）挑戰制：每隊每場 2 次，挑戰成功不扣次數。本研究用 2026 例行賽 37 萬顆主審判決的球回答：**什麼情境下挑戰最划算？球隊實際的做法離最佳有多遠？**

做法是比較「挑戰成功的收益 G」和「挑戰失敗的代價 C」，再納入球員肉眼判斷的誤差 p：

```
p × G ＞ (1 − p) × C   ⇔   p ＞ p* ＝ C ÷ (G ＋ C)
```

- **G**（模型一）：含球數的勝率模型，算出每顆球改判前後的勝率差，並用模糊斷點迴歸在真實比賽中驗證。
- **C**（模型二）：近似動態規劃，算出少一次挑戰讓之後的勝率損失多少。
- **p**（模型三）：從球員實際挑戰紀錄，以最大概似法估計判斷誤差 σ、挑戰上限 λ 和心中門檻 t。

主要結果：照最佳策略挑戰，每隊每季約可多 **1.05 勝**，球隊普遍太保守，後段最明顯。
決賽版另外做了三種穩健性檢驗（步驟 15、17）：

- 統計誤差：從勝率模型到門檻卡全部重估 100 次，95% 區間 **0.98～1.24 勝**（只重抽比賽、模型固定時 0.94～1.17）。
- 沒看過的比賽：前半季估出的門檻卡用在後半季，多 **0.87～1.00 勝**（事後最佳的 92%）。例行賽模型完全凍結用在季後賽 40 場，預測 190.7 次挑戰、實際 191 次，多 **0.93 勝**。
- 判斷誤差估錯：σ 要比估計大 **30–49%** 才會讓多贏的勝場歸零，資料顯示 σ 最多可能錯 12%。

## 快速開始：重現簡報上的數字

```bash
git clone https://github.com/Rayin118/abs-challenge-timing.git
cd abs-challenge-timing
pip install -r requirements.txt jupyter
jupyter notebook notebooks/reproduce_slides.ipynb
```

**`notebooks/reproduce_slides.ipynb` 依決賽報告簡報的頁碼（第 2–21 頁）逐頁重算數字**，每一項都印出「簡報寫的值」和「重算值」，最後彙整成對照表（208 項，202 項完全一致，其餘 6 項是簡報用文字描述的近似值，notebook 最後一格逐項列出）。模型編號和決賽簡報相同：模型一＝G、模型二＝C、模型三＝p。

- 第一次執行：repo 不含原始資料，請把設定格的 `RUN_FETCH`、`RUN_PIPELINE` 改成 `True`。notebook 會自動下載例行賽與季後賽資料（約 40–60 分鐘）並跑完整分析 02–19（約 10–15 分鐘）。
- 之後再執行：維持 `False`，直接讀 `data/processed/` 的中間檔核對。
- `RUN_BOOT=True` 會重跑 bootstrap 信賴區間（約 1.5 小時），預設使用 repo 內附的結果表。

也可以不開 notebook，直接用指令列跑完整流程：

```bash
bash run_all.sh --with-fetch     # 下載資料＋全部分析
bash run_all.sh                  # 已有資料時，只跑分析（02–19）
bash run_all.sh --with-boot      # 另外重跑 bootstrap
```

## 資料夾結構

```
abs-challenge-timing/
├── README.md
├── requirements.txt          Python 套件（鎖定版本）
├── pyproject.toml            ruff／black 設定（只用於程式風格）
├── run_all.sh                完整流程（00–19）
├── LICENSE                   MIT 授權
├── AGENTS.md                 給 AI agent 的專案說明
├── .agents/skills/abs-research/  Agent Skill：零背景詳解、常見追問、數字出處、查勝率工具
├── notebooks/
│   └── reproduce_slides.ipynb  逐頁重現簡報數字
├── scripts/                  步驟腳本 00–19，依編號執行（15–19 為決賽補充）
├── src/                      共用模組
│   ├── config.py             路徑、研究常數、隨機種子（常數旁註明來源）
│   ├── data_io.py            Statcast 載入、pickle 讀寫
│   ├── feed.py               playByPlay 解析、挑戰標記（02、17）
│   ├── calls.py              兩個來源合併、ABS 重判、剩餘挑戰數（03、17）
│   ├── zone.py               ABS 好球帶重判
│   ├── we.py                 含球數的勝率／得分期望模型（逆向歸納）
│   ├── perception.py         判斷誤差模型（機會樣本、最大概似估計、主觀機率表）
│   ├── option_value.py       動態規劃、策略模擬
│   └── rd.py                 斷點迴歸
├── data/
│   ├── ext/                  外部小檔（Savant 打者挑戰排行榜、球員姓名），已附在 repo
│   ├── raw/                  （不上傳）00、01 下載的原始資料
│   └── processed/            （不上傳）各步驟產生的中間檔
└── outputs/
    ├── tables/               結果表（CSV），已附在 repo
    └── figures/              報告與簡報用圖（PNG），已附在 repo
```

`data/raw/` 和 `data/processed/` 合計約 1.5 GB，不放進 repo（見 `.gitignore`），由 notebook 或 `run_all.sh` 重新產生。

## 步驟與輸出

| 步驟 | 內容 | 主要輸出 | 決賽報告頁 |
|---|---|---|---|
| 00 | 從 Baseball Savant 逐日下載 Statcast（716,792 球） | `data/raw/statcast/statcast_2026_MM.parquet` | 6 |
| 01 | 從 MLB Stats API 下載 2,429 場 playByPlay（含挑戰紀錄） | `data/raw/feed/2026/*.json.gz` | 6 |
| 02 | 攤平成每一球、找出 10,558 次挑戰 | `processed/pitches_2026.parquet` | 2 |
| 03 | 合併兩個來源、ABS 規則重判、推算剩餘挑戰次數 | `processed/calls_2026.parquet` | 2、6 |
| 04 | 勝率模型、驗證、每顆球的 G | `processed/calls_2026_G.parquet`、`we_model.pkl`、`tables/we_calibration.csv` | 5、7 |
| 05 | 判斷誤差模型（σ、λ、t） | `processed/opps_2026.parquet`、`perception.pkl`、`tables/perc_*.csv` | 10 |
| 06 | 動態規劃算 C、最佳門檻、各策略勝場 | `processed/nodes_opt.parquet`、`tables/dp_*.csv` | 9、14 |
| 07 | 門檻卡、實際 vs 最佳、各隊差異 | `tables/card_*.csv`、`h2_*.csv`、`h3_*.csv` | 11、12、14 |
| 08 | 報告用圖 | `figures/abs_f*.png` | |
| 09 | 模糊斷點迴歸 | `tables/rd_*.csv` | 8 |
| 10 | 球數路徑、壘況分組的穩健性檢查 | `tables/cc_*.csv` | 8（附錄） |
| 11 | 得失分目標 vs 勝率目標 | `tables/ro_*.csv` | |
| 12 | 和 Savant 排行榜核對 | `tables/savant_compare_*.csv` | |
| 13 | 簡報補充表（例子、壘況門檻、因素重要性、口訣吻合度、貝氏換算） | `tables/slide_examples.csv` 等 8 個表 | 9、11 |
| 14 | 簡報用圖 | `figures/slide_p*.png` | |
| 15 | 決賽補充：σ 倍數網格與歸零點、σ 機制、前後半季檢驗、球員差異、全流程 bootstrap | `tables/finals_sigma_*.csv`、`finals_split_*.csv`、`finals_players*.csv`、`finals_fullboot_*.csv` | 15、17、18 |
| 16 | 下載 2026 季後賽 playByPlay 與 Statcast（40 場） | `data/raw/feed/2026_post/`、`data/raw/statcast_post/` | 16 |
| 17 | 季後賽前瞻檢驗（例行賽模型完全凍結） | `tables/post_*.csv` | 16 |
| 18 | 球員層級拆解、前瞻預測、和 Savant 排行榜比較 | `tables/finals_player_gain.csv`、`finals_savant*.csv` | 18 |
| 19 | 決賽簡報用表：逐局最佳門檻、例外門檻、G 明細 | `tables/finals_inning_thresholds.csv` 等 4 個檔 | 5、7、19 |

每支腳本開頭的說明寫了做法、輸入輸出和執行方式，例如 `python scripts/05_perception.py`。

## 決賽簡報對照

決賽簡報（報告 21 頁＋附錄）新增的數字，出處如下。其餘數字（G、C、p、門檻卡、勝場）沿用步驟 04–14 的結果。報告 21 頁的每個數字都可以在 notebook 裡逐頁核對。

| 決賽簡報頁 | 內容 | 結果表 | 步驟 |
|---|---|---|---|
| 15 | 全流程重估 100 次：0.98～1.24 勝（平均 1.10） | `finals_fullboot_summary.csv` | 15 `--fullboot`、`fullboot_summary` |
| 16 左 | 前半季估、後半季驗：0.87～1.00 勝，事後最佳的 92% | `finals_split_summary.csv` | 15 `split` |
| 16 右 | 季後賽：預測 190.7 次挑戰、實際 191 次，多 0.93 勝（0.17～1.67） | `post_behavior.csv`、`post_gain.csv` | 17 |
| 17 | σ 要大 30–49% 才歸零，±15% 內多 0.6～1.5 勝 | `finals_sigma_grid.csv`、`finals_sigma_breakeven.csv` | 15 `sigma_grid` |
| 17 | 不分球員時 σ 只大 3–12% | `finals_sigma_mech.csv`、`finals_split_params.csv` | 15 `sigma_mech`、`split` |
| 18 | Kyle Teel 70% vs Danny Jansen 32%，前後半季相關 0.56／0.70 | `finals_players.csv`、`finals_players_summary.csv` | 15 `players` |
| 18 | Savant 淨拿到分數：最積極的一組 34%、最保守的一組 14% | `finals_savant_bins.csv` | 18 |
| 19、附錄 | 逐局最佳門檻（還有 2 次時捕手第 1 局 48%、第 6 局 35%、第 9 局 13%） | `finals_inning_thresholds.csv` | 19 |
| 19、附錄 | 兩好球、三壞球、滿壘時門檻約減半（50% → 26%、36% → 17%） | `finals_exception_thresholds.csv` | 19 |
| 附錄 | 季後賽門檻幾乎沒變（Δ = 0.01 英吋） | `post_shift.csv` | 17 |

`outputs/tables/` 附的決賽結果表是簡報使用的正式版。在其他平台重跑時，最佳化會有第 3 位小數的差異（見「已知限制」）。

## 資料來源

- **MLB Stats API**（`statsapi.mlb.com/api/v1/game/{game_pk}/playByPlay`）：每一球的判決、球數、ABS 挑戰紀錄（`reviewDetails`）。
- **Baseball Savant Statcast**：每一球的進壘座標、好球帶上下緣、比賽狀態。
- **Baseball Savant ABS 挑戰排行榜**（`data/ext/savant_batter.csv`）：用於 12 的核對與 18 的外部比較。
- **2026 季後賽**（16 下載）：同樣來自 MLB Stats API 與 Baseball Savant，只用於 17 的前瞻檢驗。

如果已經在別的資料夾下載過 Statcast 月檔，設定環境變數即可跳過 00：

```bash
export ABS_STATCAST_DIR=/path/to/statcast   # 資料夾內為 statcast_2026_*.parquet
```

## 環境

- Python 3.10 以上，套件見 `requirements.txt`（另需 `jupyter` 才能開 notebook）。
- 記憶體約 3 GB。
- 圖的中文字型會依序找 PingFang TC、Heiti TC、Noto Sans CJK、Microsoft JhengHei。都沒有時中文會顯示成方塊。

## 已知限制

- **資料會變動**：Savant 與 MLB Stats API 偶爾會修正歷史資料，重新下載後少數數字可能和簡報有末位差異。
- **浮點環境**：不同平台的數值函式庫有 1e-16 等級差異，05 的最佳化可能放大到第 3–4 位小數。主要結論的兩位小數不受影響。例如在 Linux 驗證環境重跑時，最佳策略是 4.46 勝（簡報為 4.47），15 `sigma_mech` 的 σ 最多差約 0.01 英吋。
- **bootstrap**：沒有 `RUN_BOOT`／`--with-boot` 時，各策略勝場的 95% 區間使用 repo 內附的 `dp_boot_*.csv`，全流程重估的區間使用 `finals_fullboot_*.csv`。上游資料改變後請重跑 bootstrap。
- **季後賽樣本小**：只有 40 場，勝場的區間很寬，跨球季的檢驗要等 2027 年資料。
- **好球帶近似**：以矩形外擴一個球半徑近似 ABS 好球帶，被挑戰球的分類正確率 99.7%。
- **判斷誤差模型**：假設誤差為常態、λ 與情境無關，|m| > 6 英吋的球不進估計。
- **動態規劃**：C 以同類情境的平均估計，狀態不含跑者與球數，並假設改判之後比賽發展路徑不變。

## 程式風格

```bash
pip install ruff==0.14.0 black==25.9.0
ruff check . && black --check .
```
