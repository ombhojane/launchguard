"""Load post-graduation snapshots into per-token arrays. Depth = quote side of the pool in USD."""
from __future__ import annotations
import numpy as np, pandas as pd
from config import DATA, DATA2, DATASET, OUT

COLS = ["mint", "snapshot_time", "seconds_since_graduation", "dex_id", "price_usd", "liquidity_usd",
        "volume_5m", "volume_1h", "buys_5m", "sells_5m", "market_cap_usd"]
STATIC = ["creator_past_tokens", "creator_past_rugs", "dev_buy_pct_corrected", "initial_top10_pct_corrected",
          "initial_holder_count", "is_mayhem_mode", "trade_count_pre"]


def _p2_snapshots() -> pd.DataFrame:
    """Cloud output (SOL units, fixed grid) -> the replay's snapshot columns, in USD at that day's SOL price."""
    S = pd.read_parquet(DATA2 / "snaps.parquet")
    pre = pd.read_parquet(DATA2 / "pre.parquet", columns=["mint", "grad_time", "supply"])
    S = S.merge(pre, on="mint")
    S["supply"] = S.supply.fillna(1e9)          # creation record missing (created before 1 Aug): standard supply
    S["ts"] = (S.grad_time + pd.to_timedelta(S.t, unit="s")).dt.tz_convert("UTC").dt.tz_localize(None)
    sol = pd.read_parquet(DATA2 / "sol_usd.parquet")
    sol["day"] = sol.ts.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    S["day"] = S.ts.dt.normalize()
    S = S.merge(sol[["day", "sol_usd"]].drop_duplicates("day"), on="day", how="left")
    S["sol_usd"] = S.sol_usd.ffill().bfill()
    out = pd.DataFrame({"mint": S.mint, "ts": S.ts, "t": S.t, "dex_id": "pumpswap",
                        "price_usd": S.price_sol * S.sol_usd, "depth": S.depth_sol * S.sol_usd,
                        "volume_5m": S.volume_5m_sol * S.sol_usd, "volume_1h": S.volume_1h_sol * S.sol_usd,
                        "buys_5m": S.buys_5m, "sells_5m": S.sells_5m,
                        "market_cap_usd": S.price_sol * S.sol_usd * S.supply})
    return out.sort_values(["mint", "t"]).reset_index(drop=True)


def load_snapshots() -> pd.DataFrame:
    cache = OUT / "snaps.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    if DATASET.startswith("p2"):
        S = _p2_snapshots(); S.to_parquet(cache); return S
    S = pd.read_parquet(DATA / "postgard_snapshots.parquet", columns=COLS)
    S = S[S.seconds_since_graduation <= 26 * 3600].copy()
    S["ts"] = S.snapshot_time.dt.tz_convert("UTC").dt.tz_localize(None)
    S["t"] = S.seconds_since_graduation
    S["depth"] = S.liquidity_usd / 2.0          # quote-side USD depth; NaN while the venue reports none
    S = S.drop(columns=["snapshot_time", "seconds_since_graduation", "liquidity_usd"])
    S = S.sort_values(["mint", "t"]).reset_index(drop=True)
    S.to_parquet(cache)
    return S


def load_static() -> pd.DataFrame:
    cache = OUT / "static.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    T = _static(); T.to_parquet(cache)
    return T


def _static() -> pd.DataFrame:
    if DATASET.startswith("p2"):
        T = pd.read_parquet(DATA2 / "pre.parquet")
        T = T.rename(columns={"dev_buy_pct": "dev_buy_pct_corrected", "initial_top10_pct": "initial_top10_pct_corrected"})
        T["creator_past_rugs"] = np.nan            # not observable in the raw event stream
        T["is_mayhem_mode"] = T.is_mayhem_mode.astype(float)
        cols = ["name", "symbol", "creator_past_tokens", "creator_past_rugs", "dev_buy_pct_corrected",
                "initial_top10_pct_corrected", "initial_holder_count", "is_mayhem_mode", "trade_count_pre"]
        return T.drop_duplicates("mint").set_index("mint")[cols]
    T = pd.read_parquet(DATA / "tokens.parquet",
                        columns=["mint", "name", "symbol", "creator_past_tokens", "creator_past_rugs",
                                 "dev_buy_pct_corrected", "initial_top10_pct_corrected", "initial_holder_count",
                                 "is_mayhem_mode", "trade_count", "top10_pct_suspect"])
    M = pd.read_parquet(DATA / "migrations.parquet", columns=["mint"])
    T = T[T.mint.isin(M.mint)].drop_duplicates("mint").rename(columns={"trade_count": "trade_count_pre"})
    bad = T.top10_pct_suspect.astype(str).str.lower().isin(["true", "1"])
    T.loc[bad, "initial_top10_pct_corrected"] = np.nan      # flagged as unreliable by the source
    T["is_mayhem_mode"] = T.is_mayhem_mode.astype(float)
    return T.drop(columns=["top10_pct_suspect"]).set_index("mint")
