"""Very short holds on the bonding curve (Figure 3): buy right after a given point in the launch and sell after H seconds, priced on the
curve state after the last trade at or before entry + H (exact constant-product maths, fees, transaction cost). Rules fixed before scoring."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import launch_replay as L
from launch_eval import dayboot

H = (5, 10, 20, 30, 60, 90)
con = L.con_with(L.L)
con.execute("""CREATE TABLE ek AS SELECT mint, t, slot, dslot, w, is_buy, sol, vsr, vtr, slot*100000 + tx_index AS k FROM e""")
con.execute("CREATE TABLE cc AS SELECT mint, creator, ctime, vsr0, vtr0 FROM c WHERE mint IN (SELECT DISTINCT mint FROM ek)")
# per-token context known at the entry point
con.execute("""CREATE TABLE ctx AS SELECT cc.mint, cc.ctime, hour(cc.ctime) AS hr,
    coalesce(sum(CASE WHEN ek.dslot = 0 AND ek.w = cc.creator AND ek.is_buy THEN ek.sol END), 0) AS dev_buy_sol,
    count(DISTINCT CASE WHEN ek.dslot = 0 AND ek.w <> cc.creator AND ek.is_buy THEN ek.w END) AS slot0_others,
    count(DISTINCT CASE WHEN ek.dslot > 0 AND ek.t <= 10 AND ek.is_buy AND ek.w <> cc.creator THEN ek.w END) AS indep_buyers_10s
    FROM cc LEFT JOIN ek USING (mint) GROUP BY ALL""")
ENTRIES = {
    "A. right after the creator's own buy (block 0)": "ek.dslot = 0 AND ek.w = cc.creator",
    "B. first block open to outsiders (after all block-0 trades)": "ek.dslot = 0",
    "C. after blocks 0-1": "ek.dslot <= 1",
    "D. after blocks 0-2": "ek.dslot <= 2",
    "E. at 10 s": "ek.t <= 10",
}
rows = []
for name, cond in ENTRIES.items():
    E = con.execute(f"""SELECT cc.mint, coalesce(arg_max(ek.vsr, ek.k), any_value(cc.vsr0)) vsr, coalesce(arg_max(ek.vtr, ek.k), any_value(cc.vtr0)) vtr,
                               coalesce(max(ek.k), 0) k, coalesce(max(ek.t), 0) t0
                        FROM cc LEFT JOIN ek ON ek.mint = cc.mint AND {cond} GROUP BY cc.mint""").df()
    if name.startswith("E"):
        E["t0"] = 10.0
    E["tok"] = L.buy_curve(L.SIZE, E.vsr.values, E.vtr.values); E["p_in"] = E.vsr / E.vtr
    con.register("ent", E)
    out = E[["mint"]].copy()
    for h in H:
        X = con.execute(f"""SELECT ent.mint, arg_max(ek.vsr, ek.k) ev, arg_max(ek.vtr, ek.k) et FROM ent JOIN ek ON ek.mint = ent.mint
                             AND ek.k > ent.k AND ek.t <= ent.t0 + {h} GROUP BY 1""").df()
        X = E.merge(X, on="mint", how="left")
        out[f"r{h}"] = L.sell_curve(X.tok, X.ev.fillna(X.vsr), X.et.fillna(X.vtr)) / L.SIZE - 1
    # practitioner exit: take profit at 2x within 90 s (all, or half + rest at 90 s)
    X = con.execute("""SELECT ent.mint, arg_min(ek.vsr, ek.k) hv, arg_min(ek.vtr, ek.k) ht FROM ent JOIN ek ON ek.mint = ent.mint
                        AND ek.k > ent.k AND ek.t <= ent.t0 + 90 AND ek.vsr / ek.vtr >= 2 * ent.p_in GROUP BY 1""").df()
    X = E.merge(X, on="mint", how="left")
    tp = np.where(X.hv.notna(), L.sell_curve(X.tok, X.hv, X.ht) / L.SIZE - 1, np.nan)
    out["tp2x_90"] = np.where(np.isnan(tp), out.r90, tp)
    half = np.where(X.hv.notna(), (L.sell_curve(X.tok / 2, X.hv, X.ht) + L.sell_curve(X.tok / 2, X.hv, X.ht)) / L.SIZE - 1, np.nan)
    out["half2x_90"] = np.where(np.isnan(half), out.r90, (np.nan_to_num(half) + out.r90) / 2)
    out["entry"] = name; rows.append(out)
P = pd.concat(rows).merge(con.execute("SELECT * FROM ctx").df(), on="mint")
# tokens this creator had already graduated before this launch
P = P.merge(con.execute('''WITH cg AS (SELECT c.creator, g.gtime FROM c JOIN gr g USING (mint))
    SELECT cc.mint, count(cg.gtime) AS cr_grad_before FROM cc LEFT JOIN cg ON cg.creator = cc.creator AND cg.gtime < cc.ctime GROUP BY 1''').df(), on="mint")
P["block"] = np.where(P.ctime < pd.Timestamp(L.SPLIT[0], tz="UTC"), "train", np.where(P.ctime < pd.Timestamp(L.SPLIT[1], tz="UTC"), "tune", "final"))
P["day"] = pd.to_datetime(P.ctime).dt.floor("D")
P.to_parquet(L.R / "period2" / "short_hold.parquet")
FILT = {"all tokens": lambda X: X.mint.notna(),
        "3+ independent buyers in first 10 s": lambda X: X.indep_buyers_10s >= 3,
        "dev buy >= 0.5 SOL": lambda X: X.dev_buy_sol >= 0.5,
        "18-24 UTC": lambda X: X.hr >= 18,
        "no other block-0 buyers (no bundle)": lambda X: X.slot0_others == 0,
        "all three practitioner filters": lambda X: (X.indep_buyers_10s >= 3) & (X.dev_buy_sol >= 0.5) & (X.hr >= 18)}
res = []
for (en, bl), X in P.groupby(["entry", "block"]):
    if bl == "tune":
        continue
    for fn, f in FILT.items():
        if en.startswith("E") is False and fn.startswith("3+"):
            continue                     # independent-buyer count is only known at the 10 s entry
        S = X[f(X)]
        for col in [f"r{h}" for h in H] + ["tp2x_90", "half2x_90"]:
            r = S[col].to_numpy()
            if len(r) < 30:
                continue
            lo, hi = dayboot(r, S.day.to_numpy(), B=400)
            res.append(dict(entry=en, block=bl, filter=fn, exit=col, n=len(r), mean=r.mean(), lo=lo, hi=hi, median=np.median(r), win=(r > 0).mean()))
R = pd.DataFrame(res); R.to_csv(L.R / "period2" / "short_hold.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 500)
F = R[R.block == "final"]
print(F[F["filter"] == "all tokens"].pivot_table(index="entry", columns="exit", values="mean").round(3).to_string())
print("\nwin rate, all tokens, final"); print(F[F["filter"] == "all tokens"].pivot_table(index="entry", columns="exit", values="win").round(3).to_string())
print("\nbest cell per entry x filter (final):")
b = F.loc[F.groupby(["entry", "filter"])["mean"].idxmax()]
print(b[["entry", "filter", "exit", "n", "mean", "lo", "hi", "median", "win"]].round(3).to_string(index=False))
print("\ncells with CI > 0 on final:"); print(F[F.lo > 0][["entry", "filter", "exit", "n", "mean", "lo", "hi", "win"]].round(3).to_string(index=False))
T = R[R.block == "train"]; print("\ncells with CI > 0 on train:", len(T[T.lo > 0]))
print(T[T.lo > 0][["entry", "filter", "exit", "n", "mean", "lo", "hi", "win"]].round(3).head(30).to_string(index=False))
