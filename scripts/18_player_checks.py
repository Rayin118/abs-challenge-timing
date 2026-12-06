"""18_player_checks.py：回應初審評語「以球員個別資料，前瞻檢驗約一勝的增益推估」（不改動 01–17 的任何輸出）。

三項檢查
    (1) decomp：把「最佳 − 實際」的 1.05 勝拆到每位球員。
        一步近似：每個節點的收益 payoff ＝ G（真的判錯，m > 0）或 −C_k（沒判錯，k ＝ 當下剩餘次數）。
        球員的增益 ＝ Σ（最佳策略的挑戰機率 q_k − 實際有沒有挑戰）× payoff，單位是勝場（整季加總）。
        全部加總後除以隊-場次再乘 162，應接近 DP 的 1.05。
        打擊方歸給打者，守備方歸給捕手（fielder_2）。
    (2) prospective：前瞻檢驗。只用前半季（7/1 以前）的資料：
        a. 前半季的「每次機會增益」能不能預測後半季的「每次機會增益」（球員層級的穩定性）。
        b. 前半季估的門檻偏好 α_H1，能不能預測後半季實際拿到的價值（每次機會的實現收益）。
    (3) savant：外部真實結果。打者的 α 和 Baseball Savant 排行榜（不是本研究模型算的）比較：
        runs_taken_percent（可拿的分數中拿到幾成）、淨拿到 ＝（runs_gained − runs_cost）÷ poss_runs、
        runs_above_average。
        如果「球隊太保守」成立，門檻越低（α 越負、越積極）的打者，Savant 的淨拿到應該越高。
輸入
    data/processed/nodes_opt.parquet（06）、opps_2026.parquet（05）；outputs/tables/finals_players.csv（15 players）；
    data/ext/savant_batter.csv、player_names.csv
輸出
    outputs/tables/finals_player_gain.csv、finals_player_checks_summary.csv、finals_savant.csv、finals_savant_bins.csv
對應簡報（決賽版）
    第 18 頁右半：Savant 淨拿到分數，最積極的一組 34%、最保守的一組 14%（finals_savant_bins.csv）
執行
    python scripts/18_player_checks.py     # 約 10 秒
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import EXT, HALF_SPLIT_DATE, MIN_OPPS_PLAYER, NODES_OPT, OPPS, SEASON_GAMES, TAB  # noqa: E402

#: 全季門檻與 15 players 相同，前後半季各至少一半的機會才列入穩定性比較
MIN_FULL = MIN_OPPS_PLAYER
MIN_HALF = {k: v // 2 for k, v in MIN_OPPS_PLAYER.items()}
SUMMARY: list[dict] = []


def note(key: str, value: object, detail: str = "") -> None:
    """記一筆摘要（寫入 finals_player_checks_summary.csv）並印出。"""
    SUMMARY.append({"key": key, "value": value, "detail": detail})
    print(f"{key:40s} {value}  {detail}")


def corr(x: pd.Series, y: pd.Series) -> tuple[float, float, float, int]:
    """Pearson r、p 值、Spearman ρ、n。"""
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    r, p = stats.pearsonr(x, y)
    rho = stats.spearmanr(x, y).statistic
    return float(r), float(p), float(rho), int(m.sum())


def load_nodes() -> pd.DataFrame:
    """06 的節點表（最佳策略的挑戰機率 q、Ĉ），加上一步近似的收益與球員、前後半季。"""
    n = pd.read_parquet(NODES_OPT)
    n = n[n.rem_eligible.isin([1, 2])].copy()
    k2 = n.rem_eligible.eq(2).values
    n["q_opt"] = np.where(k2, n.q2, n.q1)
    n["C"] = np.where(k2, n.C2, n.C1)
    n["payoff"] = np.where(n.m > 0, n.G, -n.C)
    n["gain"] = (n.q_opt - n.challenged) * n.payoff
    n["real"] = n.challenged * n.payoff
    n["player"] = np.where(n.side.eq("off"), n.batter, n.fielder_2)
    dates = pd.read_parquet(OPPS, columns=["game_pk", "game_date"]).drop_duplicates("game_pk")
    n = n.merge(dates, on="game_pk", how="left")
    n["half"] = np.where(pd.to_datetime(n.game_date) < pd.Timestamp(HALF_SPLIT_DATE), "H1", "H2")
    return n


def decomp(n: pd.DataFrame) -> pd.DataFrame:
    """(1) 把最佳 − 實際拆到每位球員（打者、捕手），寫出 finals_player_gain.csv。"""
    team_games = n.groupby(["game_pk", "team_home"]).ngroups  # 隊-場次（每場兩隊各一次）
    total = n.gain.sum() / team_games * SEASON_GAMES
    note("one_step_gain_per_team_season", round(total, 3), f"隊-場次 {team_games}；DP 版為 1.05")
    for side in ("off", "def"):
        note(f"gain_share_{side}", round(n.loc[n.side.eq(side), "gain"].sum() / n.gain.sum(), 3))

    g = (
        n.groupby(["side", "player"])
        .agg(n_opp=("gain", "size"), n_chal=("challenged", "sum"), gain=("gain", "sum"), real=("real", "sum"))
        .reset_index()
    )
    for h in ("H1", "H2"):
        gh = (
            n[n.half.eq(h)]
            .groupby(["side", "player"])
            .agg(**{f"n_{h}": ("gain", "size"), f"gain_{h}": ("gain", "sum"), f"real_{h}": ("real", "sum")})
        )
        g = g.merge(gh.reset_index(), on=["side", "player"], how="left")
    names = pd.read_csv(EXT / "player_names.csv").drop_duplicates("id").set_index("id")["name"]
    g["name"] = names.reindex(g.player).values
    fp = pd.read_csv(TAB / "finals_players.csv")[["player", "side", "alpha", "alpha_H1", "alpha_H2"]]
    g = g.merge(fp, on=["player", "side"], how="left")

    # 集中度：增益前 10% 的球員占多少
    for side in ("off", "def"):
        s = g[g.side.eq(side)].sort_values("gain", ascending=False)
        top = max(1, int(round(len(s) * 0.1)))
        note(f"top10pct_share_{side}", round(s.gain.head(top).sum() / s.gain.sum(), 3), f"{top}/{len(s)} 位")
        big = s[s.n_opp >= MIN_FULL[side]]
        note(
            f"gain_per_player_{side}_p10_p50_p90",
            [round(v, 3) for v in big.gain.quantile([0.1, 0.5, 0.9])],
            f"機會 ≥ {MIN_FULL[side]}，{len(big)} 位；單位：勝（整季）",
        )
        # 增益和 α 的關係（全季）
        r, p, rho, k = corr(big.alpha, big.gain / big.n_opp * 1000)
        note(f"alpha_vs_gain_per1000_{side}", round(r, 3), f"p={p:.3g} ρ={rho:.3f} n={k}")
    g.to_csv(TAB / "finals_player_gain.csv", index=False)
    return g


def prospective(g: pd.DataFrame) -> None:
    """(2) 前半季的增益、門檻偏好能不能預測後半季。"""
    for side in ("off", "def"):
        s = g[g.side.eq(side) & (g.n_H1 >= MIN_HALF[side]) & (g.n_H2 >= MIN_HALF[side])].copy()
        s["gpo_H1"] = s.gain_H1 / s.n_H1 * 1000
        s["gpo_H2"] = s.gain_H2 / s.n_H2 * 1000
        s["rpo_H2"] = s.real_H2 / s.n_H2 * 1000
        r, p, rho, k = corr(s.gpo_H1, s.gpo_H2)
        note(f"H1gain_vs_H2gain_{side}", round(r, 3), f"p={p:.3g} ρ={rho:.3f} n={k}（每千次機會的增益）")
        r, p, rho, k = corr(s.alpha_H1, s.gpo_H2)
        note(f"alphaH1_vs_H2gain_{side}", round(r, 3), f"p={p:.3g} ρ={rho:.3f} n={k}")
        r, p, rho, k = corr(s.alpha_H1, s.rpo_H2)
        note(f"alphaH1_vs_H2realized_{side}", round(r, 3), f"p={p:.3g} ρ={rho:.3f} n={k}（後半季實際拿到的價值）")
        # 前半季最保守的 1/3 vs 最積極的 1/3：後半季每千次機會實際拿到的價值
        q = s.alpha_H1.quantile([1 / 3, 2 / 3]).values
        lo, hi = s[s.alpha_H1 <= q[0]], s[s.alpha_H1 >= q[1]]
        d = hi.rpo_H2.mean() - lo.rpo_H2.mean()
        t = stats.ttest_ind(hi.rpo_H2, lo.rpo_H2, equal_var=False)
        note(
            f"H2realized_conservative_minus_aggressive_{side}",
            round(d, 3),
            f"積極 1/3 {lo.rpo_H2.mean():.3f}、保守 1/3 {hi.rpo_H2.mean():.3f}"
            f"（勝率百分點×10／千次），Welch p={t.pvalue:.3g}",
        )


def savant(g: pd.DataFrame) -> None:
    """(3) 打者 α 與 Baseball Savant 排行榜（外部結果）的關係，依 α 分五組。"""
    sv = pd.read_csv(EXT / "savant_batter.csv")
    names = pd.read_csv(EXT / "player_names.csv").drop_duplicates("id")
    # 依姓名對應（和 12 相同的做法），同名者剔除
    dup = names.name.duplicated(keep=False)
    id_of = names[~dup].set_index("name")["id"]
    sv["player"] = sv.entity_name.map(id_of)
    b = g[g.side.eq("off")].merge(sv, on="player", how="inner", suffixes=("", "_sv"))
    note("savant_matched_batters", len(b), f"Savant 共 {len(sv)} 位（只列出至少挑戰 1 次的打者）")
    b = b[b.n_opp >= MIN_FULL["off"]].copy()
    b["net_taken"] = (b.runs_gained - b.runs_cost) / b.poss_runs
    b["raa_per_poss"] = b.runs_above_average / b.poss_runs
    for col in ("runs_taken_percent", "net_taken", "raa_per_poss"):
        for a in ("alpha", "alpha_H1"):
            r, p, rho, k = corr(b[a], b[col])
            note(f"savant_{a}_vs_{col}", round(r, 3), f"p={p:.3g} ρ={rho:.3f} n={k}")
    # 模型算的「每千次機會增益」（越大＝離最佳越遠）vs Savant 淨拿到
    b["gpo"] = b.gain / b.n_opp * 1000
    r, p, rho, k = corr(b.gpo, b.net_taken)
    note(
        "savant_modelgap_vs_net_taken",
        round(r, 3),
        f"p={p:.3g} ρ={rho:.3f} n={k}（模型說離最佳越遠，Savant 是否拿得越少）",
    )
    # 依 α 五等分
    b["alpha_bin"] = pd.qcut(b.alpha, 5, labels=["最積極", "2", "3", "4", "最保守"])
    bins = b.groupby("alpha_bin", observed=True).agg(
        n=("player", "size"),
        alpha=("alpha", "mean"),
        chal_per_100=("n_chal", "sum"),
        opp=("n_opp", "sum"),
        runs_taken_percent=("runs_taken_percent", "mean"),
        net_taken=("net_taken", "mean"),
        runs_gained=("runs_gained", "sum"),
        runs_cost=("runs_cost", "sum"),
        poss_runs=("poss_runs", "sum"),
        model_gap_per1000=("gpo", "mean"),
    )
    bins["chal_per_100"] = bins.chal_per_100 / bins.opp * 100
    bins["pooled_net_taken"] = (bins.runs_gained - bins.runs_cost) / bins.poss_runs
    bins = bins.drop(columns=["opp"])
    print(bins.round(3).to_string())
    bins.to_csv(TAB / "finals_savant_bins.csv")
    b.to_csv(TAB / "finals_savant.csv", index=False)


def main() -> None:
    """跑三項檢查並寫出摘要。"""
    n = load_nodes()
    g = decomp(n)
    prospective(g)
    savant(g)
    pd.DataFrame(SUMMARY).to_csv(TAB / "finals_player_checks_summary.csv", index=False)


if __name__ == "__main__":
    main()
