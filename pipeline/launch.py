"""Launch-phase (bonding-curve) data for every Pump.fun token, Aug-Oct 2026 (Slinky21/Pumpfun_v2_dataset, CC BY 4.0).

Runs on the cloud VM after pipeline.py's meta stage (needs out/creates.parquet, out/graduates.parquet).
Stages
  cmeta  : creates.parquet -> cmeta.parquet (one row per token: creation time/slot, creator, signer, name, symbol, uri, mayhem,
           initial virtual reserves)
  early  : each trade file -> early/<file>.parquet: every launchpad trade within EARLY_S of its token's creation, with the
           exact curve state after the trade (virtual and real reserves) and the fee rate
  wallets: early/*.parquet -> wallet_day.parquet (per wallet and UTC day: tokens traded, SOL in/out, snipes, wins, first-seen)
  grads  : launch-phase trades of every graduated token -> early_grad.parquet
  sample : early trades of a 10% hash sample of tokens -> early_sample.parquet (for local replay)
"""
from __future__ import annotations
import argparse, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
from pipeline import files, fetch

EARLY_S = 3600


def stage_cmeta(out: Path):
    con = duckdb.connect()
    con.execute(f"""COPY (
      SELECT mint, min(block_time) AS ctime, min(slot) AS cslot, any_value(creator) AS creator, any_value(tx_signer) AS signer,
             any_value(token_name) AS name, any_value(symbol) AS symbol, any_value(uri) AS uri, any_value(is_mayhem_mode) AS mayhem,
             any_value(token_program) AS token_program, any_value(token_total_supply) / 1e6 AS supply,
             any_value(virtual_sol_reserves) / 1e9 AS vsr0, any_value(virtual_token_reserves) / 1e6 AS vtr0,
             any_value(real_token_reserves) / 1e6 AS rtr0
      FROM read_parquet('{out / "creates.parquet"}') GROUP BY mint) TO '{out / "cmeta.parquet"}' (FORMAT parquet)""")
    print("cmeta", con.execute(f"SELECT count(*), min(ctime), max(ctime) FROM read_parquet('{out / 'cmeta.parquet'}')").fetchone(), flush=True)


def _early(src: str, dst: Path, cmeta: Path):
    con = duckdb.connect(); con.execute("SET threads TO 2")
    con.execute(f"""COPY (
      SELECT t.mint, epoch_us(t.block_time) / 1e6 - epoch_us(c.ctime) / 1e6 AS t, t.block_time, t.slot, t.slot - c.cslot AS dslot,
             t.tx_index, t.trade_user AS w, coalesce(t.is_buy, false) AS is_buy, t.ix_name,
             t.sol_amount / 1e9 AS sol, t.token_amount / 1e6 AS tok,
             t.virtual_sol_reserves / 1e9 AS vsr, t.virtual_token_reserves / 1e6 AS vtr, t.real_sol_reserves / 1e9 AS rsr,
             coalesce(t.fee_basis_points, 0) + coalesce(t.creator_fee_basis_points, 0) AS fee_bps
      FROM read_parquet('{src}') t JOIN read_parquet('{cmeta}') c ON t.mint = c.mint
      WHERE t.block_time >= c.ctime AND t.block_time <= c.ctime + INTERVAL {EARLY_S} SECOND
    ) TO '{dst}' (FORMAT parquet)""")


def stage_early(out: Path, raw: Path, workers: int, local: list[str] | None):
    d = out / "early"; d.mkdir(exist_ok=True)
    todo = local or files("trade")

    def one(p):
        dst = d / (Path(p).stem + ".parquet")
        if dst.exists():
            return 0
        t = time.time(); src = Path(p) if local else fetch(p, raw)
        _early(str(src), dst, out / "cmeta.parquet")
        if not local:
            src.unlink(missing_ok=True)
        print(f"early {Path(p).name} -> {dst.stat().st_size / 1e6:.1f} MB in {time.time() - t:.0f}s", flush=True)
        return 1
    with ThreadPoolExecutor(workers) as ex:
        print("early files", sum(ex.map(one, todo)), flush=True)


def stage_wallets(out: Path):
    con = duckdb.connect(); con.execute("SET preserve_insertion_order = false")
    E = out / "early" / "*.parquet"
    con.execute(f"""CREATE TABLE pos AS
      SELECT w, mint, min(block_time) AS first_time, min(dslot) AS first_dslot,
             sum(CASE WHEN is_buy THEN sol ELSE 0 END) AS sol_in, sum(CASE WHEN NOT is_buy THEN sol ELSE 0 END) AS sol_out,
             count(*) AS n_trades
      FROM read_parquet('{E}') GROUP BY w, mint""")
    con.execute(f"""COPY (
      SELECT w, date_trunc('day', first_time) AS day, count(*) AS n_tok, sum(sol_in) AS sol_in, sum(sol_out) AS sol_out,
             sum(CASE WHEN first_dslot <= 2 THEN 1 ELSE 0 END) AS n_snipe,
             sum(CASE WHEN sol_out > sol_in AND sol_in > 0 THEN 1 ELSE 0 END) AS n_win,
             sum(CASE WHEN sol_in > 0 THEN 1 ELSE 0 END) AS n_bought, sum(n_trades) AS n_trades
      FROM pos GROUP BY 1, 2) TO '{out / "wallet_day.parquet"}' (FORMAT parquet)""")
    print("wallet_day", con.execute(f"SELECT count(*), count(DISTINCT w) FROM read_parquet('{out / 'wallet_day.parquet'}')").fetchone(), flush=True)


def stage_sample(out: Path, mod: int = 10):
    con = duckdb.connect(); con.execute("SET preserve_insertion_order = false")
    con.execute(f"""COPY (SELECT * FROM read_parquet('{out / "early" / "*.parquet"}') WHERE hash(mint) % {mod} = 0
                         ORDER BY mint, slot, tx_index) TO '{out / "early_sample.parquet"}' (FORMAT parquet)""")
    print("early_sample", con.execute(f"SELECT count(*), count(DISTINCT mint) FROM read_parquet('{out / 'early_sample.parquet'}')").fetchone(), flush=True)


def stage_grads(out: Path):
    con = duckdb.connect(); con.execute("SET preserve_insertion_order = false")
    con.execute(f"""COPY (SELECT e.* FROM read_parquet('{out / "early" / "*.parquet"}') e
      JOIN (SELECT mint, grad_time FROM read_parquet('{out / "grads.parquet"}')) g USING (mint)
      WHERE e.block_time <= g.grad_time ORDER BY e.mint, e.slot, e.tx_index) TO '{out / "early_grad.parquet"}' (FORMAT parquet)""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cmeta", "early", "wallets", "sample", "grads", "all"])
    ap.add_argument("--out", default="out"); ap.add_argument("--raw", default="raw")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--local", nargs="*")
    a = ap.parse_args()
    out, raw = Path(a.out), Path(a.raw); raw.mkdir(exist_ok=True, parents=True)
    for s in ([a.stage] if a.stage != "all" else ["cmeta", "early", "wallets", "sample", "grads"]):
        t = time.time()
        {"cmeta": lambda: stage_cmeta(out), "early": lambda: stage_early(out, raw, a.workers, a.local),
         "wallets": lambda: stage_wallets(out), "sample": lambda: stage_sample(out), "grads": lambda: stage_grads(out)}[s]()
        print(f"stage {s} done in {time.time() - t:.0f}s", flush=True)
