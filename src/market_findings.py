"""Descriptive patterns of the post-graduation memecoin market (all 5,694 replay launches, 19 Jun - 14 Jul 2026).
Purely descriptive: nothing here is used to tune a strategy. Output: period1/market_*.csv and printed tables."""
import numpy as np, pandas as pd
import config as C
from data import load_snapshots

P = pd.read_parquet(C.OUT / "scored_paths.parquet")
S = load_snapshots()
out = {}

# 1. how prices evolve: price relative to the price at 5 min, at fixed times
S = S.merge(P[["mint", "t_dec", "p_dec", "block", "el"]], on="mint")
S["r"] = S.price_usd / S.p_dec
marks = [60, 300, 600, 900, 1800, 3600, 3 * 3600, 6 * 3600, 24 * 3600]
traj = []
for m in marks:
    w = S[(S.t >= m * 0.9) & (S.t <= m * 1.1)].groupby("mint").r.last()
    traj.append({"t": m, "n": len(w), "q10": w.quantile(.1), "median": w.median(), "q90": w.quantile(.9),
                 "below_half": (w < .5).mean(), "below_10pct": (w < .1).mean(), "above_2x": (w > 2).mean()})
T1 = pd.DataFrame(traj); T1.to_csv(C.OUT / "market_trajectory.csv", index=False)

# 2. volatility: absolute log return per ~60 s snapshot, by time since graduation
S = S.sort_values(["mint", "t"])
S["lr"] = np.log(S.price_usd).groupby(S.mint).diff().abs()
bins = [0, 300, 900, 3600, 6 * 3600, 26 * 3600]
S["phase"] = pd.cut(S.t, bins, labels=["0-5 min", "5-15 min", "15-60 min", "1-6 h", "6-26 h"])
V = S.groupby("phase", observed=True).lr.agg(median="median", mean="mean", p99=lambda x: x.quantile(.99)).reset_index()
V["share_moves_over_20pct"] = S.groupby("phase", observed=True).lr.apply(lambda x: (x > np.log(1.2)).mean()).values
V.to_csv(C.OUT / "market_volatility.csv", index=False)

# 3. pool depth and tradability
E = P.copy()
dep = pd.DataFrame({"share_with_pool_depth_at_entry": [E.d_entry.gt(0).mean()],
                    "share_depth_ge_1000": [E.d_entry.ge(1000).mean()],
                    "median_depth_usd": [E.d_entry.median()],
                    "pass_hard_gate": [E.el.mean()]})
# 4. dead-on-arrival cluster: shallow pool, little trading at 5 min
E["doa"] = (E.vol5m < 200) & (E.depth_now < 2000)
doa = E.groupby("doa").agg(n=("mint", "size"), halved=("min_r_1h", lambda x: (x < .5).mean()),
                          median_end_r=("end_r_1h", "median"), creator_rugs_median=("creator_past_rugs", "median"),
                          launchpad_trades_median=("trade_count_pre", "median"))
# 5. pump then dump: run-up in the first 5 min vs what happens next
E["runup"] = pd.cut(E.r_now, [0, .5, .9, 1.1, 2, 5, np.inf], labels=["crashed <0.5x", "0.5-0.9x", "flat", "1.1-2x", "2-5x", ">5x"])
RU = E[E.el].groupby("runup", observed=True).agg(n=("mint", "size"), halve_next_hour=("min_r_1h", lambda x: (x < .5).mean()),
                                               median_next_hour=("end_r_1h", "median"),
                                               mean_trade_ret=("ret", "mean"), win=("ret", lambda x: (x > 0).mean()))
# 6. activity: buys in the 5 min before the decision
E["buys_q"] = pd.qcut(E.buys5m.rank(method="first"), 5, labels=["lowest", "2", "3", "4", "highest"])
BQ = E[E.el].groupby("buys_q", observed=True).agg(n=("mint", "size"), median_buys=("buys5m", "median"),
                                                 halve_next_hour=("min_r_1h", lambda x: (x < .5).mean()),
                                                 mean_trade_ret=("ret", "mean"))
# 7. creator history
E["creator"] = pd.cut(E.creator_past_rugs, [-1, 0, 2, 10, 1e9], labels=["0 rugs", "1-2", "3-10", ">10"])
CR = E[E.el].groupby("creator", observed=True).agg(n=("mint", "size"), halve_next_hour=("min_r_1h", lambda x: (x < .5).mean()),
                                                  mean_trade_ret=("ret", "mean"))
# 8. winners concentration (gated trades, all blocks)
G = E[E.el].ret.dropna().sort_values(ascending=False)
conc = {"n_trades": len(G), "mean": G.mean(), "median": G.median(), "win_rate": (G > 0).mean(),
        "share_over_2x": (G > 1).mean(), "top1pct_share_of_gains": G[G > 0].head(max(1, len(G) // 100)).sum() / G[G > 0].sum(),
        "mean_without_top1pct": G.iloc[len(G) // 100:].mean()}
# 9. time of day (UTC hour of decision)
E["hour"] = E.ts_dec.dt.hour
HR = E[E.el].groupby(pd.cut(E.hour, [-1, 5, 11, 17, 23], labels=["00-06", "06-12", "12-18", "18-24"]), observed=True).agg(
    n=("mint", "size"), halve_next_hour=("min_r_1h", lambda x: (x < .5).mean()), mean_trade_ret=("ret", "mean"))
# 10. stop-loss effect (per-trade, gated)
from baselines import unit_ret
Eg = E[E.el]
stop = {"with_30pct_stop": unit_ret(Eg, "s").mean(), "no_stop": unit_ret(Eg, "n").mean(),
        "share_stopped": (Eg.reason_s == "stop").mean(),
        "stop_exit_price_vs_trigger_median": (Eg.p_exit_s[Eg.reason_s == "stop"] / (0.7 * Eg.p_entry[Eg.reason_s == "stop"])).median()}
pd.set_option("display.width", 220)
for name, df in [("trajectory (price relative to the price at 5 min)", T1), ("volatility per ~60 s step", V), ("depth", dep),
                 ("dead-on-arrival cluster", doa), ("run-up in first 5 min -> next hour (gate-eligible)", RU),
                 ("buys in last 5 min (quintiles) -> next hour", BQ), ("creator rug history", CR),
                 ("time of day (UTC)", HR)]:
    print(f"\n== {name}\n{df.round(3).to_string()}")
    df.to_csv(C.OUT / f"market_{name.split()[0].replace('-', '_')}.csv")
print("\n== winners concentration", {k: round(v, 3) for k, v in conc.items()})
print("== stop-loss", {k: round(v, 3) for k, v in stop.items()})
