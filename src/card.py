"""Point-in-time card. card(rows, t_d) may only use rows with t <= t_d; test_leakage.py enforces this."""
from __future__ import annotations
import numpy as np, pandas as pd

CARD = ["r_now", "r_min", "r_max", "r_last_step", "depth_now", "depth_ratio", "depth_known", "vol5m", "buys5m",
        "sells5m", "buy_share", "vol_per_depth", "mcap", "n_snap", "on_pumpswap"]


def card(rows: pd.DataFrame, t_d: float) -> dict:
    """rows: one token's snapshots sorted by t. Returns features known at t_d."""
    w = rows[rows.t <= t_d]
    if len(w) == 0:
        return {k: np.nan for k in CARD}
    last = w.iloc[-1]
    p0 = w.price_usd.iloc[0]
    r = w.price_usd.to_numpy() / p0
    d = w.depth.dropna()
    depth_now = last.depth if np.isfinite(last.depth) else np.nan
    bs = last.buys_5m + last.sells_5m
    return {
        "r_now": r[-1], "r_min": r.min(), "r_max": r.max(),
        "r_last_step": r[-1] / r[-2] - 1 if len(r) > 1 else np.nan,
        "depth_now": depth_now,
        "depth_ratio": depth_now / d.iloc[0] if len(d) and d.iloc[0] > 0 else np.nan,
        "depth_known": float(np.isfinite(depth_now)),
        "vol5m": last.volume_5m, "buys5m": last.buys_5m, "sells5m": last.sells_5m,
        "buy_share": last.buys_5m / bs if bs > 0 else np.nan,
        "vol_per_depth": last.volume_5m / depth_now if depth_now and depth_now > 0 else np.nan,
        "mcap": last.market_cap_usd, "n_snap": float(len(w)),
        "on_pumpswap": float(last.dex_id == "pumpswap"),
    }
