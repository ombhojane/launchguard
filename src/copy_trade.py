"""Copy-trading test (Luo et al. report +3% per coin for copiers): skilled wallets are picked on the train block only (wallet-day
history), the copier buys d blocks after the skilled wallet's first buy of a token and sells after H seconds, or when the copied
wallet sells (mirror exit). Scored on tune and final."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import launch_replay as L
from launch_eval import dayboot

con = L.con_with(L.L)
con.execute(f"""CREATE TABLE sk AS SELECT w, sum(n_tok) n, (sum(sol_out) - sum(sol_in)) / sum(sol_in) roi, sum(sol_out) - sum(sol_in) pnl
    FROM read_parquet('{L.L / 'wallet_day.parquet'}') WHERE day < DATE '{L.SPLIT[0]}' GROUP BY w HAVING sum(n_tok) >= 20 AND sum(sol_in) > 1""")
q = con.execute("SELECT quantile_cont(roi, 0.9), quantile_cont(roi, 0.99), count(*) FROM sk").fetchone(); print("train skill cut (top 10%, 1%), wallets:", q)
con.execute(f"CREATE TABLE top AS SELECT w, roi >= {q[1]} AS top1 FROM sk WHERE roi >= {q[0]} AND pnl > 0")
con.execute("CREATE TABLE ek AS SELECT mint, t, slot, dslot, w, is_buy, sol, vsr, vtr, slot*100000 + tx_index AS k FROM e")
con.execute(f"""CREATE TABLE sig AS SELECT ek.mint, arg_min(ek.slot, ek.k) s_slot, arg_min(ek.t, ek.k) s_t, arg_min(ek.w, ek.k) sw,
    bool_or(top.top1) any_top1, count(DISTINCT ek.w) n_skilled
    FROM ek JOIN top USING (w) JOIN c USING (mint) WHERE ek.is_buy AND ek.w <> c.creator AND c.ctime >= TIMESTAMP '{L.SPLIT[0]}' GROUP BY 1""")
print("tokens with a skilled-wallet buy (tune+final):", con.execute("SELECT count(*) FROM sig").fetchone())
rows = []
for d in (0, 1, 2, 5):
    E = con.execute(f"""SELECT sig.mint, sig.sw, sig.s_slot, any_value(c.ctime) ctime, arg_max(ek.vsr, ek.k) vsr, arg_max(ek.vtr, ek.k) vtr, max(ek.k) k, max(ek.t) t0
        FROM sig JOIN ek ON ek.mint = sig.mint AND ek.slot <= sig.s_slot + {d} JOIN c ON c.mint = sig.mint GROUP BY 1, 2, 3""").df()
    E["tok"] = L.buy_curve(L.SIZE, E.vsr.values, E.vtr.values); con.register("ent", E)
    out = E[["mint", "ctime"]].copy(); out["delay_blocks"] = d
    for h in (5, 30, 60, 300):
        X = E.merge(con.execute(f"""SELECT ent.mint, arg_max(ek.vsr, ek.k) ev, arg_max(ek.vtr, ek.k) et FROM ent JOIN ek ON ek.mint = ent.mint
              AND ek.k > ent.k AND ek.t <= ent.t0 + {h} GROUP BY 1""").df(), on="mint", how="left")
        out[f"r{h}"] = L.sell_curve(X.tok, X.ev.fillna(X.vsr), X.et.fillna(X.vtr)) / L.SIZE - 1
    # mirror exit: sell right after the copied wallet's first sell (+d blocks), else at 1 h
    X = E.merge(con.execute(f"""WITH fs AS (SELECT ent.mint, min(ek.slot) fslot FROM ent JOIN ek ON ek.mint = ent.mint AND ek.w = ent.sw AND NOT ek.is_buy
              AND ek.k > ent.k GROUP BY 1)
          SELECT fs.mint, arg_max(ek.vsr, ek.k) ev, arg_max(ek.vtr, ek.k) et FROM fs JOIN ek ON ek.mint = fs.mint AND ek.slot <= fs.fslot + {d} GROUP BY 1""").df(),
        on="mint", how="left")
    X2 = E.merge(con.execute("SELECT ent.mint, arg_max(ek.vsr, ek.k) lsv, arg_max(ek.vtr, ek.k) ltv FROM ent JOIN ek USING (mint) GROUP BY 1").df(), on="mint", how="left")
    out["mirror"] = L.sell_curve(X.tok, X.ev.fillna(X2.lsv), X.et.fillna(X2.ltv)) / L.SIZE - 1
    rows.append(out)
P = pd.concat(rows).merge(con.execute("SELECT mint, any_top1, n_skilled FROM sig").df(), on="mint")
P["block"] = np.where(P.ctime < pd.Timestamp(L.SPLIT[1], tz="UTC"), "tune", "final"); P["day"] = pd.to_datetime(P.ctime).dt.floor("D")
P.to_parquet(L.R / "period2" / "copy_trade.parquet")
res = []
for (d, bl), X in P.groupby(["delay_blocks", "block"]):
    for fn, S in (("any top-10% wallet", X), ("top-1% wallet", X[X.any_top1]), ("2+ skilled wallets", X[X.n_skilled >= 2])):
        for col in ("r5", "r30", "r60", "r300", "mirror"):
            r = S[col].to_numpy(); lo, hi = dayboot(r, S.day.to_numpy(), B=300)
            res.append(dict(delay_blocks=d, block=bl, signal=fn, exit=col, n=len(r), mean=r.mean(), lo=lo, hi=hi, median=np.median(r), win=(r > 0).mean()))
R = pd.DataFrame(res); R.to_csv(L.R / "period2" / "copy_trade.csv", index=False)
pd.set_option("display.width", 220)
print(R[R.block == "final"].pivot_table(index=["signal", "delay_blocks"], columns="exit", values="mean").round(3).to_string())
print("\ncells with CI > 0:"); print(R[R.lo > 0].round(3).to_string(index=False))
