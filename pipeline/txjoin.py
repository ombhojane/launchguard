"""Attach transaction metadata (signers, priority fee, Jito tip, programs) and in-transaction SOL transfers to early trades.
Runs on the VM. Inputs: out/early_sample.parquet, out/early_grad.parquet, out/cmeta.parquet.
Outputs: out/txm_early.parquet (one row per early-trade transaction), out/xfer_early.parquet (transfers touching the sample /
graduated mints or sent by a token creator)."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import duckdb
from pipeline import files, fetch

OUT, RAW = Path(sys.argv[1]), Path(sys.argv[2])


def prep():
    con = duckdb.connect()
    con.execute(f"""COPY (SELECT DISTINCT slot, tx_index FROM (
        SELECT slot, tx_index FROM read_parquet('{OUT}/early_sample.parquet') UNION ALL
        SELECT slot, tx_index FROM read_parquet('{OUT}/early_grad.parquet'))) TO '{OUT}/early_keys.parquet' (FORMAT parquet)""")
    con.execute(f"""COPY (SELECT DISTINCT mint FROM (SELECT mint FROM read_parquet('{OUT}/early_sample.parquet') UNION ALL
        SELECT mint FROM read_parquet('{OUT}/early_grad.parquet'))) TO '{OUT}/early_mints.parquet' (FORMAT parquet)""")
    con.execute(f"COPY (SELECT DISTINCT creator AS w FROM read_parquet('{OUT}/cmeta.parquet')) TO '{OUT}/creators.parquet' (FORMAT parquet)")


def one(kind, p):
    d = OUT / f"{kind}_early"; d.mkdir(exist_ok=True); dst = d / (Path(p).stem + ".parquet")
    if dst.exists():
        return
    t = time.time(); src = fetch(p, RAW); con = duckdb.connect(); con.execute("SET threads TO 2")
    if kind == "txmeta":
        con.execute(f"""COPY (SELECT m.slot, m.tx_index, m.first_signer, m.num_signers, m.priority_fee, m.compute_unit_price,
              m.tip_provider, m.tip_amount, m.ix_count, m.iix_count, m.ordered_unique_parent_program_discriminants_hash AS prog_hash,
              m.unique_programs
            FROM read_parquet('{src}') m SEMI JOIN read_parquet('{OUT}/early_keys.parquet') k ON m.slot = k.slot AND m.tx_index = k.tx_index
            ) TO '{dst}' (FORMAT parquet)""")
    else:
        con.execute(f"""COPY (SELECT block_time, slot, tx_index, from_wallet, to_wallet, amount / 1e9 AS sol, token_address
            FROM read_parquet('{src}') t
            WHERE token_address IN (SELECT mint FROM read_parquet('{OUT}/early_mints.parquet'))
               OR from_wallet IN (SELECT w FROM read_parquet('{OUT}/creators.parquet'))) TO '{dst}' (FORMAT parquet)""")
    src.unlink(missing_ok=True)
    print(kind, Path(p).name, f"{dst.stat().st_size / 1e6:.1f} MB in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    prep(); print("keys ready", flush=True)
    for kind in ("txmeta", "other"):
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda p: one(kind, p), files(kind)))
        print(kind, "done", flush=True)
    con = duckdb.connect()
    con.execute(f"COPY (SELECT * FROM read_parquet('{OUT}/txmeta_early/*.parquet')) TO '{OUT}/txm_early.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * FROM read_parquet('{OUT}/other_early/*.parquet')) TO '{OUT}/xfer_early.parquet' (FORMAT parquet)")
    print("rows", con.execute(f"SELECT count(*) FROM read_parquet('{OUT}/txm_early.parquet')").fetchone(),
          con.execute(f"SELECT count(*) FROM read_parquet('{OUT}/xfer_early.parquet')").fetchone(), flush=True)
