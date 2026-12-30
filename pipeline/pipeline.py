"""Second-period replay data from Slinky21/Pumpfun_v2_dataset (Aug-Oct 2026, CC BY 4.0, "Data provided by [Slink21]").

Runs on a cloud VM. Downloads one raw file at a time, keeps only what the replay needs, deletes the raw file.
Output (small): grads.parquet, pre.parquet (launchpad features), snaps.parquet (post-graduation snapshots).

Stages
  meta   : all graduate + create files -> grads.parquet, creates.parquet
  swaps  : each swap file -> swaps/<file>.parquet  (swaps in graduated pools, within 26 h of graduation)
  trades : each trade file -> trades/<file>.parquet (launchpad trades of graduated mints)
  build  : snapshots on a fixed grid + launchpad features

Only SOL-quoted graduations are kept (starting pool 80-90 SOL; the standard is 84.99 SOL and 206.9M tokens).
Launches quoted in other assets record 0 SOL on the launchpad and are excluded.

Price: execution price of each swap (SOL per token). Pool depth on the SOL side: sqrt(k0 * price), with k0 the
constant product at graduation (from the graduate event); the reserve rebuilt from net SOL flows is kept as a check.
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

REPO = "Slinky21/Pumpfun_v2_dataset"
WSOL = "So11111111111111111111111111111111111111112"
HORIZON_S = 26 * 3600
GRID = [20] + list(range(60, 7201, 60)) + list(range(7500, HORIZON_S + 1, 300))


def files(kind: str) -> list[str]:
    from huggingface_hub import HfApi
    fs = [f.rfilename for f in HfApi().dataset_info(REPO, files_metadata=False).siblings]
    return sorted(f for f in fs if f"/{kind}/" in f and f.endswith(".parquet"))


def fetch(path: str, raw: Path) -> Path:
    from huggingface_hub import hf_hub_download
    for a in range(6):
        try:
            return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=raw))
        except Exception as e:  # network hiccups
            print("retry", path, e, flush=True); time.sleep(5 * (a + 1))
    raise RuntimeError("download failed: " + path)


def stage_meta(out: Path, raw: Path, local: list[str] | None = None):
    con = duckdb.connect()
    for kind in ("graduate", "create"):
        paths = local or [str(fetch(p, raw)) for p in files(kind)]
        paths = [p for p in paths if f"/{kind}/" in p or f"{kind}_" in Path(p).name]
        con.execute(f"COPY (SELECT * EXCLUDE (payload_hash) FROM read_parquet({paths!r}, union_by_name=true)) "
                    f"TO '{out / (kind + 's.parquet')}' (FORMAT parquet)")
    con.execute(f"""COPY (
        SELECT g.mint, any_value(g.pool) AS pool, min(g.block_time) AS grad_time, arg_min(g.sol_amount, g.block_time) AS sol0_raw,
               arg_min(g.mint_amount, g.block_time) AS tok0_raw, any_value(g.pool_migration_fee) AS migration_fee
        FROM read_parquet('{out / "graduates.parquet"}') g GROUP BY g.mint
        HAVING arg_min(g.sol_amount, g.block_time) BETWEEN 80e9 AND 90e9) TO '{out / "grads.parquet"}' (FORMAT parquet)""")
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out / 'grads.parquet'}')").fetchone()[0]
    print("graduations", n, flush=True)


def _filter_swaps(src: str, dst: Path, grads: Path):
    con = duckdb.connect(); con.execute("SET threads TO 2")
    con.execute(f"""COPY (
      WITH s AS (
        SELECT block_time, slot, tx_index, pool, trader, input_mint, output_mint,
               input_amount, output_amount, input_decimals, output_decimals
        FROM read_parquet('{src}'))
      SELECT g.mint, s.pool, s.block_time, s.slot, s.tx_index, s.trader,
             (s.input_mint = '{WSOL}') AS is_buy,
             CASE WHEN s.input_mint = '{WSOL}' THEN s.input_amount / pow(10, s.input_decimals)
                  ELSE s.output_amount / pow(10, s.output_decimals) END AS sol,
             CASE WHEN s.input_mint = '{WSOL}' THEN s.output_amount / pow(10, s.output_decimals)
                  ELSE s.input_amount / pow(10, s.input_decimals) END AS tok
      FROM s JOIN read_parquet('{grads}') g ON s.pool = g.pool
      WHERE (s.input_mint = '{WSOL}' AND s.output_mint = g.mint OR s.output_mint = '{WSOL}' AND s.input_mint = g.mint)
        AND s.block_time >= g.grad_time AND s.block_time <= g.grad_time + INTERVAL {HORIZON_S} SECOND
    ) TO '{dst}' (FORMAT parquet)""")


def _filter_trades(src: str, dst: Path, grads: Path):
    con = duckdb.connect(); con.execute("SET threads TO 2")
    con.execute(f"""COPY (
      SELECT t.mint, t.block_time, t.slot, t.tx_index, t.trade_user, t.creator, coalesce(t.is_buy, false) AS is_buy,
             t.sol_amount / 1e9 AS sol, t.token_amount / 1e6 AS tok
      FROM read_parquet('{src}') t JOIN read_parquet('{grads}') g ON t.mint = g.mint
      WHERE t.block_time <= g.grad_time
    ) TO '{dst}' (FORMAT parquet)""")


def stage_filter(kind: str, out: Path, raw: Path, workers: int, local: list[str] | None = None):
    fn = _filter_swaps if kind == "swap" else _filter_trades
    d = out / (kind + "s"); d.mkdir(exist_ok=True)
    todo = local or files(kind)
    grads = out / "grads.parquet"

    def one(p):
        dst = d / (Path(p).stem + ".parquet")
        if dst.exists():
            return 0
        t = time.time()
        src = Path(p) if local else fetch(p, raw)
        fn(str(src), dst, grads)
        if not local:
            src.unlink(missing_ok=True)
        print(f"{kind} {Path(p).name} {src.stat().st_size / 1e9 if src.exists() else 0:.2f} GB -> "
              f"{dst.stat().st_size / 1e6:.1f} MB in {time.time() - t:.0f}s", flush=True)
        return 1
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(one, todo))
    print(kind, "files processed", n, flush=True)


def stage_build(out: Path):
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    G, S, T, C = (out / "grads.parquet", out / "swaps" / "*.parquet", out / "trades" / "*.parquet", out / "creates.parquet")
    grid = ",".join(f"({g})" for g in GRID)
    con.execute(f"""
    CREATE TABLE sw AS
      SELECT s.mint, epoch_us(s.block_time) / 1e6 - epoch_us(g.grad_time) / 1e6 AS t, s.slot, s.tx_index, s.is_buy, s.sol, s.tok,
             s.sol / nullif(s.tok, 0) AS price, g.sol0_raw / 1e9 AS sol0, g.tok0_raw / 1e6 AS tok0
      FROM read_parquet('{S}') s JOIN read_parquet('{G}') g USING (mint)
      WHERE s.tok > 0 AND s.sol > 0""")
    con.execute("""
    CREATE TABLE swc AS
      SELECT *, sum(sol) OVER w AS cum_vol, sum(is_buy::INT) OVER w AS cum_buys, sum((NOT is_buy)::INT) OVER w AS cum_sells,
             sum(CASE WHEN is_buy THEN sol ELSE -sol END) OVER w AS cum_net
      FROM sw WINDOW w AS (PARTITION BY mint ORDER BY t, slot, tx_index ROWS UNBOUNDED PRECEDING)""")
    con.execute(f"""
    CREATE TABLE grid AS
      SELECT g.mint, x.t, g.sol0_raw / 1e9 AS sol0, g.tok0_raw / 1e6 AS tok0
      FROM read_parquet('{G}') g, (VALUES {grid}) x(t)
      WHERE g.mint IN (SELECT DISTINCT mint FROM sw)""")
    asof = lambda shift, cols: f"""
      SELECT gr.mint, gr.t, {cols} FROM grid gr ASOF LEFT JOIN swc s ON gr.mint = s.mint AND gr.t - {shift} >= s.t"""
    con.execute(f"CREATE TABLE a0 AS {asof(0, 's.price, s.cum_vol, s.cum_buys, s.cum_sells, s.cum_net, s.t AS t_last')}")
    con.execute(f"CREATE TABLE a5 AS {asof(300, 's.cum_vol AS v5, s.cum_buys AS b5, s.cum_sells AS s5')}")
    con.execute(f"CREATE TABLE a60 AS {asof(3600, 's.cum_vol AS v60')}")
    con.execute(f"""COPY (
      SELECT gr.mint, gr.t,
             coalesce(a0.price, gr.sol0 / gr.tok0) AS price_sol,
             sqrt(gr.sol0 * gr.tok0 * coalesce(a0.price, gr.sol0 / gr.tok0)) AS depth_sol,
             gr.sol0 + coalesce(a0.cum_net, 0) AS depth_sol_flow,
             coalesce(a0.cum_vol, 0) - coalesce(a5.v5, 0) AS volume_5m_sol,
             coalesce(a0.cum_vol, 0) - coalesce(a60.v60, 0) AS volume_1h_sol,
             coalesce(a0.cum_buys, 0) - coalesce(a5.b5, 0) AS buys_5m,
             coalesce(a0.cum_sells, 0) - coalesce(a5.s5, 0) AS sells_5m,
             a0.t_last
      FROM grid gr JOIN a0 USING (mint, t) JOIN a5 USING (mint, t) JOIN a60 USING (mint, t)
      ORDER BY mint, t) TO '{out / "snaps.parquet"}' (FORMAT parquet)""")
    # launchpad features (definitions documented in the paper; "initial" = trades in the creation slot or the next one)
    con.execute(f"""COPY (
      WITH c AS (SELECT mint, any_value(creator) creator, min(block_time) ctime, min(slot) cslot, any_value(token_name) name,
                        any_value(symbol) symbol, any_value(is_mayhem_mode) is_mayhem_mode,
                        any_value(token_total_supply) / 1e6 AS supply FROM read_parquet('{C}') GROUP BY mint),
           g AS (SELECT * FROM read_parquet('{G}')),
           tr AS (SELECT * FROM read_parquet('{T}')),
           init AS (SELECT tr.mint, tr.trade_user, sum(CASE WHEN is_buy THEN tok ELSE -tok END) net
                    FROM tr JOIN c USING (mint) WHERE tr.slot <= c.cslot + 1 GROUP BY 1, 2),
           ranked AS (SELECT *, row_number() OVER (PARTITION BY mint ORDER BY net DESC) rk FROM init WHERE net > 0),
           top AS (SELECT mint, count(*) holders, sum(CASE WHEN rk <= 10 THEN net END) top10 FROM ranked GROUP BY mint),
           dev AS (SELECT i.mint, sum(i.net) dev FROM init i JOIN c USING (mint) WHERE i.trade_user = c.creator GROUP BY 1),
           cnt AS (SELECT mint, count(*) n FROM tr GROUP BY mint),
           hist AS (SELECT mint, count(*) OVER (PARTITION BY creator ORDER BY ctime ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) past
                    FROM c)
      SELECT g.mint, g.pool, g.grad_time, c.name, c.symbol, c.creator, c.is_mayhem_mode, c.supply,
             epoch_us(g.grad_time) / 1e6 - epoch_us(c.ctime) / 1e6 AS seconds_to_graduation,
             coalesce(cnt.n, 0) AS trade_count_pre, coalesce(hist.past, 0) AS creator_past_tokens,
             100 * coalesce(dev.dev, 0) / c.supply AS dev_buy_pct, 100 * top.top10 / c.supply AS initial_top10_pct,
             coalesce(top.holders, 0) AS initial_holder_count
      FROM g LEFT JOIN c USING (mint) LEFT JOIN top USING (mint) LEFT JOIN dev USING (mint)
             LEFT JOIN cnt USING (mint) LEFT JOIN hist USING (mint)
    ) TO '{out / "pre.parquet"}' (FORMAT parquet)""")
    for f in ("snaps", "pre"):
        print(f, con.execute(f"SELECT count(*) FROM read_parquet('{out / (f + '.parquet')}')").fetchone()[0], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["meta", "swaps", "trades", "build", "all"])
    ap.add_argument("--out", default="out"); ap.add_argument("--raw", default="raw")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--local", nargs="*", help="test mode: local parquet files instead of downloads")
    a = ap.parse_args()
    out, raw = Path(a.out), Path(a.raw); out.mkdir(exist_ok=True, parents=True); raw.mkdir(exist_ok=True, parents=True)
    st = [a.stage] if a.stage != "all" else ["meta", "swaps", "trades", "build"]
    for s in st:
        t = time.time()
        if s == "meta":
            stage_meta(out, raw, a.local)
        elif s in ("swaps", "trades"):
            stage_filter(s[:-1], out, raw, a.workers, [p for p in (a.local or []) if f"{s[:-1]}_" in Path(p).name] or None)
        else:
            stage_build(out)
        print(f"stage {s} done in {time.time() - t:.0f}s", flush=True)
