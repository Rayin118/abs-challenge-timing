"""15_finals_checks.py：決賽依初審評語補做的穩健性與延伸檢查（不改動 01–14 的任何輸出）。

目的
    初審評審的三個主要意見：
      (1) 多贏的勝場用同一季資料估計又評估 → 前半季估計、後半季檢驗（split），以及全流程 bootstrap（fullboot）
      (2) 結論對判斷誤差 σ 很敏感 → σ 倍數網格與歸零點（sigma_grid），以及 σ 可能高估的機制檢查（sigma_mech）
      (3) 建議以球員個別資料延伸 → 球員門檻差異、前後半季的穩定性、與各隊差距的關係（players）
對應簡報（決賽版）
    第 15 頁 統計誤差：fullboot（全部模型重估 100 次，0.98～1.24 勝）
    第 16 頁 沒看過的比賽：split（前半季的門檻卡用在後半季，0.87～1.00 勝，事後最佳的 92%）
    第 17 頁 判斷誤差估錯：sigma_grid（σ 要大 30–49% 才歸零）、sigma_mech（不分球員時 σ 只大 3–12%）
    第 18 頁 球員差異：players（Kyle Teel 70% vs Danny Jansen 32%，前後半季相關 0.56／0.70）
輸入
    data/processed/calls_2026.parquet、calls_2026_G.parquet、pa_2026.parquet、perception.pkl、opps_2026.parquet、
    policy_values_teamgame.parquet；outputs/tables/h3_teams.csv；data/ext/player_names.csv
輸出（全部是新檔，檔名以 finals_ 開頭）
    sigma_grid        outputs/tables/finals_sigma_grid.csv、finals_sigma_breakeven.csv
    sigma_mech        outputs/tables/finals_sigma_mech.csv
    split             outputs/tables/finals_split_summary.csv、finals_split_params.csv
                      data/processed/finals_split_perc.pkl
    players           outputs/tables/finals_players.csv、finals_players_summary.csv、finals_players_teams.csv
    --fullboot        outputs/tables/finals_fullboot_{START}.csv
    fullboot_summary  outputs/tables/finals_fullboot_summary.csv
執行
    python scripts/15_finals_checks.py --part sigma_grid   # 約 3–5 分鐘
    python scripts/15_finals_checks.py --part sigma_mech   # 約 1 分鐘
    python scripts/15_finals_checks.py --part split        # 約 3 分鐘（含 bootstrap 1,000 次）
    python scripts/15_finals_checks.py --part players      # 需要先跑 split（用到前後半季的球員效果）
    python scripts/15_finals_checks.py --fullboot 0 10     # 全流程 bootstrap 第 0–9 次（每次約 10–20 秒）
                                                           # 分批跑到 100 次
    python scripts/15_finals_checks.py --part fullboot_summary
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    C_INIT_WP,
    CALLS,
    CALLS_G,
    EDGES,
    EXT,
    FINALS_SPLIT_PERC,
    HALF_SPLIT_DATE,
    ITERS_FULLBOOT,
    ITERS_MAIN,
    M_MAX_IN,
    MIN_OPPS_PLAYER,
    N_SPLIT_BOOT,
    OPPS,
    PA,
    PERCEPTION,
    POLICY_VALUES,
    SEASON_GAMES,
    SEED_FULLBOOT,
    SEED_SPLIT_BOOT,
    SIGMA_GRID,
    SIGMA_MECH_TAUS,
    TAB,
)
from src.data_io import dump_pickle, load_pickle  # noqa: E402
from src.option_value import (  # noqa: E402
    Seq,
    build_sequences,
    cell_tables,
    load_prior,
    pstar_from_tables,
    q_from_cutoff,
    run_policy,
    season_wins,
)
from src.perception import Probit, fit_perception  # noqa: E402
from src.we import WEModel, win_gain  # noqa: E402

#: fullboot 需要的判決球欄位（只讀這些，省記憶體）
FULLBOOT_COLS = [
    "game_pk", "at_bat_number", "pitch_number", "inning", "half", "batter", "fielder_2", "balls_pre", "strikes_pre",
    "outs_when_up", "bases", "bat_score", "fld_score", "challenged", "overturned", "plate_x", "plate_z", "sz_top",
    "sz_bot", "merge_ok", "signed_dist_in", "orig_strike", "rem_eligible", "pitch_type",
]  # fmt: skip


# ---------------------------------------------------------------------------
# (2) σ 倍數網格
# ---------------------------------------------------------------------------
def sigma_grid() -> None:
    """σ × s 時：(a) 重新最佳化的上限；(b) 照目前（σ 為估計值）的門檻卡執行，實際 σ 卻是 s 倍。

    (b) 分兩種卡：英吋卡（感知英吋門檻固定）與把握卡（p* 固定，球員用自己真實 σ 下的把握程度）。
    「實際」是觀察到的成功挑戰收益，和 σ 無關。
    """
    t0 = time.time()
    perc = load_pickle(PERCEPTION)
    prior = load_prior()
    df = build_sequences()
    base = Seq(df, perc)
    init = np.where(base.valid, C_INIT_WP, 0.0)
    r = run_policy(base, init.copy(), init.copy(), iters=ITERS_MAIN, verbose=False)
    ps1 = np.where(base.valid, r["C1"] / (base.G + r["C1"] + 1e-12), 1.0)
    ps2 = np.where(base.valid, r["C2"] / (base.G + r["C2"] + 1e-12), 1.0)
    cut1, cut2 = base.cutoff(ps1), base.cutoff(ps2)
    actual = season_wins(base._mat(df.actual_gain.values).sum(1))
    print(f"基準 opt = {season_wins(r['F'][2][:, 0]):.3f}，實際 = {actual:.3f}，{time.time() - t0:.0f}s", flush=True)
    rows = []
    for s in SIGMA_GRID:
        seq = base if s == 1.0 else Seq(df, perc, s, prior)
        row = {"sigma_mult": s, "actual": actual}
        for name, lam_on in (("opt", False), ("opt_lam", True)):
            rr = run_policy(seq, init.copy(), init.copy(), lam_on=lam_on, iters=ITERS_MAIN, verbose=False)
            row[f"reopt_{name}"] = season_wins(rr["F"][2][:, 0])
            # 英吋卡：感知門檻固定為 σ 估計值下的最佳門檻
            q1, q2 = q_from_cutoff(seq, cut1, lam_on), q_from_cutoff(seq, cut2, lam_on)
            row[f"card_inch_{name}"] = season_wins(seq.backward(q1, q2)[0][2][:, 0])
            # 把握卡：p* 固定，球員依自己（真實 σ）的主觀機率判斷
            q1, q2 = seq.qprob(ps1, lam_on), seq.qprob(ps2, lam_on)
            row[f"card_conf_{name}"] = season_wins(seq.backward(q1, q2)[0][2][:, 0])
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)
    g = pd.DataFrame(rows)
    for c in [c for c in g.columns if c.startswith(("reopt", "card"))]:
        g[f"gain_{c}"] = g[c] - g.actual
    g.to_csv(TAB / "finals_sigma_grid.csv", index=False)
    # 歸零點：gain 由正轉負的 σ 倍數（線性內插）
    be = []
    for c in [c for c in g.columns if c.startswith("gain_")]:
        y, x = g[c].values, g.sigma_mult.values
        idx = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]
        if len(idx):
            i = idx[0]
            z = float(x[i] + (x[i + 1] - x[i]) * y[i] / (y[i] - y[i + 1]))
        else:
            z = np.nan
        be.append({"series": c, "breakeven_sigma_mult": z})
    pd.DataFrame(be).to_csv(TAB / "finals_sigma_breakeven.csv", index=False)
    print(pd.DataFrame(be).round(3).to_string())


# ---------------------------------------------------------------------------
# (2b) σ 可能高估的機制：讓模型吸收更多球員差異，σ 會不會變小
# ---------------------------------------------------------------------------
def sigma_mech() -> None:
    """同一套 05 模型，只改球員效果 α 的 ridge 強度 τ：τ→0 等於沒有球員效果，τ 越大球員差異吸收越多。"""
    o = pd.read_parquet(OPPS)
    rows = []
    for tau in SIGMA_MECH_TAUS:
        for side in ("def", "off"):
            d = o[(o.sideflag == side) & (o.m.abs() <= M_MAX_IN)].copy()
            mod = Probit(d, tau=tau)
            mod.fit()
            beta, gam, ls, ll, delta, alpha = mod.unpack(mod.th)
            rows.append(
                {
                    "tau": tau,
                    "side": side,
                    **{f"sigma_{e}": float(np.exp(ls[i])) for i, e in enumerate(EDGES)},
                    "lambda": float(1 / (1 + np.exp(-ll))),
                    "alpha_sd": float(alpha.std()),
                    "nll": float(mod.res.fun),
                }
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TAB / "finals_sigma_mech.csv", index=False)


# ---------------------------------------------------------------------------
# (1) 前半季估計、後半季檢驗
# ---------------------------------------------------------------------------
def split() -> None:
    """前半季（7/1 前）重建勝率模型、感知模型、最佳門檻，原封不動套到後半季比賽評估。"""
    t0 = time.time()
    calls = pd.read_parquet(CALLS)
    calls_full = pd.read_parquet(CALLS_G)
    early = (calls.game_date < pd.Timestamp(HALF_SPLIT_DATE)).values
    early_full = (calls_full.game_date < pd.Timestamp(HALF_SPLIT_DATE)).values
    g1 = set(calls.loc[early, "game_pk"])
    print(f"前半季 {len(g1):,} 場，後半季 {calls.loc[~early, 'game_pk'].nunique():,} 場", flush=True)

    # 1. 勝率模型只用前半季打席
    pa = pd.read_parquet(PA)
    we1 = WEModel(pa[pa.game_pk.isin(g1)])
    we1.table()
    we1.re_table()
    calls1 = win_gain(we1, calls)  # 全季判決球，但 G 由前半季模型算
    print(f"前半季勝率模型完成，{time.time() - t0:.0f}s", flush=True)

    # 2. 感知模型：前半季（決策用）、後半季（評估用，G 用全季模型）
    perc1 = fit_perception(calls1[early])
    perc2 = fit_perception(calls_full[~early_full])
    print(f"感知模型完成，{time.time() - t0:.0f}s", flush=True)
    for s in ("def", "off"):
        print(
            s,
            "σ 前半",
            {e: round(v, 3) for e, v in perc1[s]["sigma"].items()},
            "λ",
            round(perc1[s]["lambda"], 3),
            "| σ 後半",
            {e: round(v, 3) for e, v in perc2[s]["sigma"].items()},
            "λ",
            round(perc2[s]["lambda"], 3),
        )

    # 3. 前半季的最佳門檻（逆向動態規劃＋政策迭代）
    d1 = build_sequences(calls1[early])
    s1 = Seq(d1, perc1)
    init = np.where(s1.valid, C_INIT_WP, 0.0)
    res1 = {}
    for name, lam_on in (("opt", False), ("opt_lam", True)):
        r = run_policy(s1, init.copy(), init.copy(), lam_on=lam_on, iters=ITERS_MAIN, verbose=False)
        res1[name] = (r, cell_tables(s1, r["Fn"]))
    is1 = {
        "opt": season_wins(res1["opt"][0]["F"][2][:, 0]),
        "opt_lam": season_wins(res1["opt_lam"][0]["F"][2][:, 0]),
        "actual": season_wins(s1._mat(d1.actual_gain.values).sum(1)),
    }
    print(f"前半季樣本內：{ {k: round(v, 3) for k, v in is1.items()} }，{time.time() - t0:.0f}s", flush=True)

    # 4. 套到後半季：決策只用前半季資訊（Ĉ 對照表、前半季 G、前半季主觀機率表）
    d2_dec = build_sequences(calls1[~early])  # G 來自前半季模型
    d2_val = build_sequences(calls_full[~early_full])  # 評估用全季模型的 G
    assert (d2_dec.game_pk.values == d2_val.game_pk.values).all() and (d2_dec.seq.values == d2_val.seq.values).all()
    s_dec = Seq(d2_dec, perc1)
    full = load_pickle(PERCEPTION)
    tg_games = d2_val.groupby(["game_pk", "team_home"], sort=False).size().index.get_level_values(0).values
    # 每個政策在後半季的期望收益（每隊-場次）。「真實」感知用兩種設定：後半季自己估的、全季估的
    vals = {}
    for truth_name, ptrue in (("h2", perc2), ("full", full)):
        s_true = Seq(d2_val, ptrue)
        init = np.where(s_true.valid, C_INIT_WP, 0.0)
        vals[(truth_name, "actual")] = s_true._mat(d2_val.actual_gain.values).sum(1)
        for name, lam_on in (("opt", False), ("opt_lam", True)):
            # 樣本外：前半季的 Ĉ 對照表 + 前半季 G + 前半季主觀機率表 → 感知英吋門檻，在真實 σ 下執行
            ps1, ps2 = pstar_from_tables(res1[name][1], d2_dec, s_dec)
            cut1, cut2 = s_dec.cutoff(ps1), s_dec.cutoff(ps2)
            q1, q2 = q_from_cutoff(s_true, cut1, lam_on), q_from_cutoff(s_true, cut2, lam_on)
            vals[(truth_name, f"oos_{name}")] = s_true.backward(q1, q2)[0][2][:, 0]
            # 對照（後見之明）：直接用後半季資料最佳化，在同一個真實 σ 下評估
            r = run_policy(s_true, init.copy(), init.copy(), lam_on=lam_on, iters=ITERS_MAIN, verbose=False)
            vals[(truth_name, f"oracle_{name}")] = r["F"][2][:, 0]
        print(truth_name, {k[1]: round(season_wins(v), 3) for k, v in vals.items() if k[0] == truth_name}, flush=True)

    # 簡報全季主結果，只取後半季比賽（參考用）
    pv = pd.read_parquet(POLICY_VALUES)
    g2 = set(calls.loc[~early, "game_pk"])
    pv2 = pv[pv.game_pk.isin(g2)]

    # bootstrap：以比賽為單位重抽後半季（政策固定，不重跑動態規劃）
    tgdf = pd.DataFrame({"g": tg_games, **{f"{a}|{b}": v for (a, b), v in vals.items()}})
    by_g = tgdf.groupby("g").sum()
    n_tg = len(tgdf)
    gl = by_g.index.values
    rng = np.random.default_rng(SEED_SPLIT_BOOT)
    picks = [rng.choice(len(gl), len(gl), replace=True) for _ in range(N_SPLIT_BOOT)]
    rows = []
    for truth_name in ("h2", "full"):
        a = by_g[f"{truth_name}|actual"].values
        for name in ("opt", "opt_lam"):
            o = by_g[f"{truth_name}|oos_{name}"].values
            r_ = by_g[f"{truth_name}|oracle_{name}"].values
            bo = np.array([(o[p] - a[p]).sum() / n_tg * SEASON_GAMES for p in picks])
            br = np.array([(r_[p] - a[p]).sum() / n_tg * SEASON_GAMES for p in picks])
            bs = np.array([(o[p] - a[p]).sum() / (r_[p] - a[p]).sum() for p in picks])
            go = (o - a).sum() / n_tg * SEASON_GAMES
            gr = (r_ - a).sum() / n_tg * SEASON_GAMES
            for item, v, b in (("oos_gain", go, bo), ("oracle_gain", gr, br), ("share_captured", go / gr, bs)):
                rows.append(
                    {
                        "truth": truth_name,
                        "policy": name,
                        "item": item,
                        "value": v,
                        "lo": np.quantile(b, 0.025),
                        "hi": np.quantile(b, 0.975),
                    }
                )
        rows.append(
            {"truth": truth_name, "policy": "-", "item": "h2_actual_wins", "value": a.sum() / n_tg * SEASON_GAMES}
        )
    rows += [
        {
            "truth": "full",
            "policy": "opt",
            "item": "deck_main_result_h2_games",
            "value": season_wins(pv2.opt.values) - season_wins(pv2.actual.values),
        },
        {"truth": "-", "policy": "opt", "item": "h1_in_sample_gain", "value": is1["opt"] - is1["actual"]},
        {"truth": "-", "policy": "opt_lam", "item": "h1_in_sample_gain", "value": is1["opt_lam"] - is1["actual"]},
        {"truth": "-", "policy": "-", "item": "h1_games", "value": len(g1)},
        {"truth": "-", "policy": "-", "item": "h2_games", "value": len(gl)},
        {"truth": "-", "policy": "-", "item": "h2_team_games", "value": n_tg},
    ]
    summ = pd.DataFrame(rows)
    summ.to_csv(TAB / "finals_split_summary.csv", index=False)
    print(summ.round(3).to_string())

    # 參數對照（前半、後半、全季）
    prow = []
    for s in ("def", "off"):
        for lab, P in (("H1", perc1), ("H2", perc2), ("full", full)):
            prow.append(
                {"side": s, "sample": lab, **{f"sigma_{e}": P[s]["sigma"][e] for e in EDGES}, "lambda": P[s]["lambda"]}
            )
    pd.DataFrame(prow).to_csv(TAB / "finals_split_params.csv", index=False)
    keep = {
        h: {s: {k: P[s][k] for k in ("alpha", "n_opp", "beta", "sigma", "lambda")} for s in ("def", "off")}
        for h, P in (("H1", perc1), ("H2", perc2))
    }
    dump_pickle(keep, FINALS_SPLIT_PERC)
    print(f"完成 {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# (3) 球員個別差異
# ---------------------------------------------------------------------------
def players() -> None:
    """全季球員效果 α（門檻比平均高幾英吋）、前後半季的穩定性、捕手 α 與各隊差距的關係。"""
    full = load_pickle(PERCEPTION)
    sp = load_pickle(FINALS_SPLIT_PERC)
    o = pd.read_parquet(OPPS)
    names = pd.read_csv(EXT / "player_names.csv").drop_duplicates("id").set_index("id")["name"]
    rows, summ = [], []
    for side in ("def", "off"):
        d = o[(o.sideflag == side) & (o.m.abs() <= M_MAX_IN)]
        n = d.groupby("player").size()
        chal = d.groupby("player").challenged.sum()
        mis = d[d.m > 0].groupby("player").size()
        th = full[side]["th"]
        players_ = full[side]["players"]
        alpha = pd.Series(th[-len(players_) :], index=players_)
        t = pd.DataFrame({"alpha": alpha, "n_opp": n, "n_chal": chal, "n_missed": mis}).fillna(0)
        t["alpha_H1"], t["alpha_H2"] = sp["H1"][side]["alpha"], sp["H2"][side]["alpha"]
        t["n_H1"], t["n_H2"] = sp["H1"][side]["n_opp"], sp["H2"][side]["n_opp"]
        t["side"] = side
        t["name"] = names.reindex(t.index).values
        rows.append(t.reset_index(names="player"))
        big = t[t.n_opp >= MIN_OPPS_PLAYER[side]]
        both = t[(t.n_H1 >= MIN_OPPS_PLAYER[side] / 2) & (t.n_H2 >= MIN_OPPS_PLAYER[side] / 2)]
        summ.append(
            {
                "side": side,
                "players": len(t),
                "players_ge_min": len(big),
                "alpha_sd_ge_min": big.alpha.std(),
                "alpha_p10": big.alpha.quantile(0.1),
                "alpha_p90": big.alpha.quantile(0.9),
                "n_both_halves": len(both),
                "corr_H1_H2": both.alpha_H1.corr(both.alpha_H2),
                "spearman_H1_H2": both.alpha_H1.corr(both.alpha_H2, method="spearman"),
                "min_opps": MIN_OPPS_PLAYER[side],
            }
        )
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(TAB / "finals_players.csv", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(TAB / "finals_players_summary.csv", index=False)
    print(sm.round(3).to_string())

    # 各隊：捕手 α 的機會加權平均 vs 各隊差距（h3_teams）
    cg = o[(o.sideflag == "def") & (o.m.abs() <= M_MAX_IN)].copy()
    cg["fld_team"] = np.where(cg.half.eq("top"), cg.home_team, cg.away_team)
    a = tab[tab.side == "def"].set_index("player").alpha
    cg["alpha"] = cg.fielder_2.map(a).fillna(0)
    team_a = cg.groupby("fld_team").alpha.mean().rename("catcher_alpha")
    bg = o[(o.sideflag == "off") & (o.m.abs() <= M_MAX_IN)].copy()
    bg["bat_team"] = np.where(bg.half.eq("top"), bg.away_team, bg.home_team)
    ab = tab[tab.side == "off"].set_index("player").alpha
    bg["alpha"] = bg.batter.map(ab).fillna(0)
    team_b = bg.groupby("bat_team").alpha.mean().rename("batter_alpha")
    h3 = pd.read_csv(TAB / "h3_teams.csv").set_index("team")
    tt = h3[["gap_opt_actual"]].join(team_a).join(team_b)
    tt.to_csv(TAB / "finals_players_teams.csv")
    print(tt.round(3).sort_values("gap_opt_actual").to_string())
    print(
        "相關：捕手 α vs 差距",
        round(tt.gap_opt_actual.corr(tt.catcher_alpha), 3),
        "；打者 α vs 差距",
        round(tt.gap_opt_actual.corr(tt.batter_alpha), 3),
    )
    cols = ["name", "alpha", "n_opp", "n_chal", "alpha_H1", "alpha_H2"]
    for side in ("def", "off"):
        b = tab[(tab.side == side) & (tab.n_opp >= MIN_OPPS_PLAYER[side])].sort_values("alpha")
        print(side, "最積極 5 位：\n", b.head(5)[cols].round(2).to_string())
        print(side, "最保守 5 位：\n", b.tail(5)[cols].round(2).to_string())


# ---------------------------------------------------------------------------
# (2c) 全流程 bootstrap：重抽比賽後，勝率模型、感知模型、動態規劃全部重估
# ---------------------------------------------------------------------------
def fullboot(start: int, n: int) -> None:
    """第 b 次用種子 SEED_FULLBOOT + b 重抽比賽，從勝率模型開始全部重估（不同於 06 的 bootstrap 固定感知參數）。"""
    t0 = time.time()
    calls = pd.read_parquet(CALLS, columns=FULLBOOT_COLS)
    pa = pd.read_parquet(PA)
    games = np.sort(calls.game_pk.unique())
    cidx = calls.groupby("game_pk").indices
    pidx = pa.groupby("game_pk").indices
    out = []
    for b in range(start, start + n):
        rng = np.random.default_rng(SEED_FULLBOOT + b)
        draw = rng.choice(games, len(games), replace=True)
        ci = [cidx[g] for g in draw]
        pi = [pidx.get(g, np.array([], dtype=int)) for g in draw]
        # 重抽到的比賽給新的 game_pk（0, 1, …），同一場抽到兩次會被當成兩場
        cb = calls.iloc[np.concatenate(ci)].reset_index(drop=True)
        cb["game_pk"] = np.repeat(np.arange(len(draw)), [len(x) for x in ci])
        pb = pa.iloc[np.concatenate(pi)].reset_index(drop=True)
        pb["game_pk"] = np.repeat(np.arange(len(draw)), [len(x) for x in pi])
        we = WEModel(pb)
        we.table()
        we.re_table()
        cb = win_gain(we, cb)
        perc = fit_perception(cb)
        d = build_sequences(cb)
        seq = Seq(d, perc)
        init = np.where(seq.valid, C_INIT_WP, 0.0)
        row = {"b": b, "actual": season_wins(seq._mat(d.actual_gain.values).sum(1))}
        for name, lam_on in (("opt", False), ("opt_lam", True)):
            r = run_policy(seq, init.copy(), init.copy(), lam_on=lam_on, iters=ITERS_FULLBOOT, verbose=False)
            row[name] = season_wins(r["F"][2][:, 0])
        row.update({f"sig_def_{e}": perc["def"]["sigma"][e] for e in EDGES})
        row.update({f"sig_off_{e}": perc["off"]["sigma"][e] for e in EDGES})
        out.append(row)
        print(b, {k: round(v, 3) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(out).to_csv(TAB / f"finals_fullboot_{start:03d}.csv", index=False)


def fullboot_summary() -> None:
    """合併 finals_fullboot_*.csv，輸出最佳 − 實際的分位數區間。"""
    files = sorted(TAB.glob("finals_fullboot_[0-9]*.csv"))
    f = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    # 同一個 b 的種子固定，重跑的結果相同：分批方式不同而重複時只留一筆
    f = f.drop_duplicates("b", keep="last")
    rows = []
    for k in ("opt", "opt_lam"):
        g = f[k] - f.actual
        rows.append(
            {
                "item": f"{k}_minus_actual",
                "B": len(f),
                "mean": g.mean(),
                "lo": g.quantile(0.025),
                "hi": g.quantile(0.975),
                "sd": g.std(),
            }
        )
    for c in [c for c in f.columns if c.startswith("sig_")]:
        rows.append(
            {
                "item": c,
                "B": len(f),
                "mean": f[c].mean(),
                "lo": f[c].quantile(0.025),
                "hi": f[c].quantile(0.975),
                "sd": f[c].std(),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "finals_fullboot_summary.csv", index=False)
    print(out.round(3).to_string())


PARTS = {
    "sigma_grid": sigma_grid,
    "sigma_mech": sigma_mech,
    "split": split,
    "players": players,
    "fullboot_summary": fullboot_summary,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="決賽補充檢查")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--part", choices=list(PARTS))
    grp.add_argument("--fullboot", type=int, nargs=2, metavar=("START", "N"), help="全流程 bootstrap 第 START 起 N 次")
    a = ap.parse_args()
    if a.fullboot:
        fullboot(*a.fullboot)
    else:
        PARTS[a.part]()
