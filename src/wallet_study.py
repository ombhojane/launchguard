"""Who makes money at launch? Wallet totals, how well snipers' profits persist, and the return of block-0 buyers (Table 6).
Needs the wallet-level tables, which are not redistributed: rebuild them with pipeline/ (see the README). Prints aggregates only."""
import duckdb, numpy as np, pandas as pd
import launch_replay as L

con = L.con_with(L.L)
W = f"read_parquet('{L.L / 'wallet_day.parquet'}')"
print("== all wallets, first hour of every launch")
print(con.execute(f"""WITH t AS (SELECT w, sum(n_tok) n, sum(sol_in) i, sum(sol_out) o, sum(n_snipe) s FROM {W} GROUP BY w)
  SELECT count(*) wallets, avg((o > i)::INT) share_profitable, count(*) FILTER (WHERE s >= 0.5 * n AND n >= 50) heavy_snipers,
         sum(CASE WHEN s >= 0.5 * n AND n >= 50 THEN o - i END) heavy_sniper_profit_sol,
         sum(CASE WHEN n < 10 THEN o - i END) casual_profit_sol FROM t""").df().T.to_string())
H = con.execute(f"""SELECT w, day < '{L.SPLIT[0]}' AS first_half, sum(n_tok) n, sum(sol_in) i, sum(sol_out) o, sum(n_snipe) s FROM {W} GROUP BY 1, 2""").df()
A, B = H[H.first_half].set_index("w"), H[~H.first_half].set_index("w")
sn = A[(A.n >= 50) & (A.s >= .5 * A.n)].assign(pnl=lambda d: d.o - d.i).join(B[["i", "o"]], rsuffix="_b", how="inner")
top = sn[sn.pnl > sn.pnl.quantile(.9)]
print(f"== top tenth of heavy snipers before {L.SPLIT[0]}: {(top.o_b > top.i_b).mean():.1%} profitable again after it")

# block-0 buyers other than the creator: first-hour profit after fees, tips and priority fees
con.execute(f"""CREATE TABLE cf AS SELECT DISTINCT to_wallet w, from_wallet creator FROM read_parquet('{L.L / 'xfer_early.parquet'}')
   WHERE from_wallet IN (SELECT creator FROM c)""")
con.execute("""CREATE TABLE pos AS
  WITH x AS (SELECT e.*, c.creator, c.ctime FROM e JOIN c USING (mint)),
  lst AS (SELECT mint, arg_max(vsr, slot * 100000 + tx_index) lsv, arg_max(vtr, slot * 100000 + tx_index) ltv FROM e GROUP BY 1),
  b0 AS (SELECT DISTINCT mint, w, creator, ctime FROM x WHERE dslot = 0 AND is_buy AND w <> creator)
  SELECT b0.mint, b0.w, b0.creator, b0.ctime, sum(CASE WHEN x.is_buy THEN x.sol ELSE 0 END) sol_in,
    sum(CASE WHEN NOT x.is_buy THEN x.sol ELSE 0 END) sol_out, sum(CASE WHEN x.is_buy THEN x.tok ELSE -x.tok END) tok_left,
    any_value(lst.lsv) lsv, any_value(lst.ltv) ltv
  FROM b0 JOIN x ON x.mint = b0.mint AND x.w = b0.w JOIN lst ON lst.mint = b0.mint GROUP BY ALL""")
P = con.execute("""
  WITH prior AS (SELECT p.mint, p.w, count(DISTINCT q.mint) n_same_creator FROM pos p JOIN pos q ON q.w = p.w AND q.creator = p.creator AND q.ctime < p.ctime GROUP BY 1, 2),
  anyb0 AS (SELECT p.mint, p.w, count(DISTINCT q.mint) n_before FROM pos p JOIN pos q ON q.w = p.w AND q.ctime < p.ctime GROUP BY 1, 2)
  SELECT pos.*, coalesce(prior.n_same_creator, 0) n_same_creator, coalesce(anyb0.n_before, 0) n_before, (cf.w IS NOT NULL) funded
  FROM pos LEFT JOIN prior USING (mint, w) LEFT JOIN anyb0 USING (mint, w) LEFT JOIN cf ON cf.w = pos.w AND cf.creator = pos.creator""").df()
tl = P.tok_left.clip(lower=0).to_numpy()
P["pnl"] = P.sol_out - P.sol_in + np.where(tl > 0, (P.lsv - P.lsv * P.ltv / (P.ltv + tl)) * (1 - L.FEE), 0)   # unsold tokens at the last curve price
P["grp"] = np.select([P.funded, P.n_same_creator >= 1, P.n_before >= 20, P.n_before >= 1],
                     ["funded by the creator", "bought this creator's block 0 before", "serial sniper (20+ tokens)", "occasional (1-19 tokens)"],
                     "new single-use wallet")
con.register("p", P)
T = con.execute(f"""WITH t AS (SELECT e.mint, e.w, sum(coalesce(m.tip_amount, 0) + coalesce(m.priority_fee, 0)) / 1e9 cost
    FROM e JOIN p USING (mint, w) LEFT JOIN read_parquet('{L.L / 'txm_early.parquet'}') m ON m.slot = e.slot AND m.tx_index = e.tx_index GROUP BY 1, 2)
  SELECT grp, CASE WHEN p.ctime < '{L.SPLIT[0]}' THEN '1 train' WHEN p.ctime < '{L.SPLIT[1]}' THEN '2 tune' ELSE '3 test' END blk,
         count(*) positions, sum(p.pnl) pnl, sum(cost) cost, sum(p.sol_in) sol_in, sum(((p.pnl - cost) > 0)::INT) wins
  FROM p JOIN t USING (mint, w) GROUP BY ALL""").df()
def roi(g): return pd.Series({"positions": g.positions.sum(), "return": (g.pnl.sum() - g.cost.sum()) / g.sol_in.sum(), "win_rate": g.wins.sum() / g.positions.sum()})
print("\n== block-0 buyers, after fees, tips and priority fees"); print(T.groupby("grp").apply(roi, include_groups=False).round(3).to_string())
print("wallets per group:", P.groupby("grp").w.nunique().to_dict())
S = T[T.grp.str.startswith("serial")]; print("serial snipers by period part, before tips:", (S.set_index("blk").pnl / S.set_index("blk").sol_in).round(3).sort_index().to_dict())
