"""Per-pool swap statistics from the filtered swaps (run on the VM after pipeline.py)."""
import sys, duckdb
out = sys.argv[1]
con = duckdb.connect()
con.execute(f"""
COPY (
  WITH s AS (SELECT w.*, epoch(w.block_time) - epoch(p.grad_time) AS t FROM read_parquet('{out}/swaps/*.parquet') w
             JOIN read_parquet('{out}/pre.parquet') p USING (mint))
  SELECT mint,
    count(*) AS n_swaps, count(DISTINCT trader) AS n_traders,
    min(t) AS t_first_swap,
    max(sol) AS max_swap_sol, arg_max(t, sol) AS t_max_swap, arg_max(trader, sol) AS max_swap_trader,
    max(CASE WHEN t <= 300 THEN sol END) AS max_swap_sol_5m,
    max(CASE WHEN t > 300 AND t <= 3960 THEN sol END) AS max_swap_sol_hold,
    sum(CASE WHEN sol >= 500 THEN 1 ELSE 0 END) AS n_swaps_500sol,
    sum(CASE WHEN t <= 300 THEN 1 ELSE 0 END) AS n_swaps_5m,
    count(DISTINCT CASE WHEN t <= 300 THEN trader END) AS n_traders_5m
  FROM s GROUP BY mint) TO '{out}/pool_stats.parquet' (FORMAT parquet)""")
con.execute(f"""COPY (SELECT trader, count(DISTINCT mint) AS pools, sum(sol) AS sol, min(block_time) AS first
  FROM read_parquet('{out}/swaps/*.parquet') WHERE sol >= 500 GROUP BY trader) TO '{out}/whale_wallets.parquet' (FORMAT parquet)""")
print("pool_stats done")
