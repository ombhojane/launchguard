"""Replay engine: per-token trade paths, then an account simulation shared by every strategy.

Timing: a decision made on snapshot i is executed at snapshot i+1 (about 60 s later).
Execution: constant-product pool with quote-side depth D (USD) and mid price p.
  buy  A usd -> tokens = (D/p) * a / (D + a),  a = A*(1-fee) - tx
  sell n tok -> usd    = D * n / (D/p + n) * (1-fee) - tx
A pool whose depth has collapsed therefore returns almost nothing, whatever its last quoted price.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import config as C
from card import card, CARD
from data import load_snapshots, load_static, STATIC


def build_paths(S: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per token: card at the decision, entry and exit snapshots (independent of position size)."""
    cache = C.OUT / "paths.parquet"
    use_cache = S is None
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    S = load_snapshots() if S is None else S
    rows = []
    for mint, g in S.groupby("mint", sort=False):
        t = g.t.to_numpy(); p = g.price_usd.to_numpy(); dep = g.depth.to_numpy()
        i = int(np.searchsorted(t, C.DECISION_T))           # decision snapshot: first with t >= DECISION_T
        if i >= len(t) - 1 or t[i] > C.DECISION_T + 180:
            continue                                        # no timely decision snapshot
        e = i + 1                                           # entry executes on the next snapshot
        if t[e] - t[i] > 300:
            continue
        rec = {"mint": mint, "t_dec": t[i], "ts_dec": g.ts.iloc[i], "ts_entry": g.ts.iloc[e],
               "p_dec": p[i], "p_entry": p[e], "d_entry": dep[e], **card(g, t[i])}
        # exit: stop decided at first j>e with p[j] <= (1-STOP) p[e], executed at j+1; else time exit
        depf = pd.Series(dep).ffill().to_numpy()            # last depth seen so far (no look-ahead)
        for stop, tag in ((C.STOP, "s"), (None, "n")):
            j_time = int(np.searchsorted(t, t[e] + C.HOLD_S))
            reason = "time"
            if j_time >= len(t):
                j_time, reason = len(t) - 1, "data_end"
            x = j_time
            if stop is not None:
                hit = np.nonzero(p[e + 1:j_time + 1] <= (1 - stop) * p[e])[0]
                if len(hit):
                    x, reason = min(e + 1 + hit[0] + 1, len(t) - 1), "stop"
            rec.update({f"ts_exit_{tag}": g.ts.iloc[x], f"p_exit_{tag}": p[x], f"d_exit_{tag}": depf[x],
                        f"d_exit_raw_{tag}": dep[x], f"reason_{tag}": reason, f"t_held_{tag}": t[x] - t[e]})
        win = (t > t[e]) & (t <= t[e] + C.HOLD_S)
        rec["min_r_1h"] = p[win].min() / p[e] if win.any() else np.nan
        rec["end_r_1h"] = p[j_time] / p[e]
        rec["obs_1h"] = float(t[-1] >= t[e] + 0.8 * C.HOLD_S)
        rows.append(rec)
    P = pd.DataFrame(rows).join(load_static(), on="mint").sort_values("ts_dec").reset_index(drop=True)
    P["block"] = np.where(P.ts_dec < pd.Timestamp(C.TRAIN_END), "train",
                          np.where(P.ts_dec < pd.Timestamp(C.TUNE_END), "tune", "final"))
    for b in (C.TRAIN_END, C.TUNE_END):                      # 2 h embargo before each border
        P.loc[(P.ts_dec >= pd.Timestamp(b) - pd.Timedelta(hours=2)) & (P.ts_dec < pd.Timestamp(b)), "block"] = "embargo"
    if use_cache:
        P.to_parquet(cache)
    return P


def buy(usd, p, depth, fee, tx):
    a = usd * (1 - fee) - tx
    return 0.0 if a <= 0 or not depth > 0 else (depth / p) * a / (depth + a)


def sell(n, p, depth, fee, tx):
    if n <= 0 or not depth > 0 or not p > 0:
        return 0.0
    return max(0.0, depth * n / (depth / p + n) * (1 - fee) - tx)


def run(P: pd.DataFrame, take: np.ndarray, *, gate: bool = True, halt: bool = False, stop: bool = True, fee=None, tx=None,
        size_frac=None, size_mult: np.ndarray | None = None) -> dict:
    """Simulate one account over tokens P (time-ordered). take[k]: strategy wants token k.
    gate=True applies the hard limits (depth floor, slippage guard, size cap, minimum size);
    halt=True adds the daily loss limit."""
    fee = C.FEE if fee is None else fee; tx = C.TX_USD if tx is None else tx
    size_frac = C.SIZE_FRAC if size_frac is None else size_frac
    tag = "s" if stop else "n"
    ev = [(r.ts_entry, 1, k) for k, r in enumerate(P.itertuples()) if take[k]]
    cash, open_pos, trades = C.START_CASH, {}, []
    import heapq
    heap = [(ts.value, kind, k) for ts, kind, k in ev]; heapq.heapify(heap)
    A = P.to_dict("records")
    day, day_open, halted = None, cash, False
    curve = []
    while heap:
        tsv, kind, k = heapq.heappop(heap)
        r = A[k]
        equity = cash + sum(v["cost"] for v in open_pos.values())
        d = pd.Timestamp(tsv).date()
        if d != day:
            day, day_open, halted = d, equity, False
        if kind == 1:
            depth = r["d_entry"]
            if not (depth > 0):
                trades.append({"k": k, "status": "no_depth"}); continue     # venue reports no pool: cannot execute
            size = size_frac * equity * (1.0 if size_mult is None else size_mult[k])
            if gate:
                if halt and halted:
                    trades.append({"k": k, "status": "halted"}); continue
                if not (C.SLIP_LO <= r["p_entry"] / r["p_dec"] <= C.SLIP_HI):
                    trades.append({"k": k, "status": "gate_slippage"}); continue
                if depth < C.MIN_DEPTH:
                    trades.append({"k": k, "status": "gate_depth"}); continue
                size = min(size, C.CAP_DEPTH * depth)
                if size < C.MIN_POS:
                    trades.append({"k": k, "status": "gate_size"}); continue
            size = min(size, cash)
            if size <= tx:
                trades.append({"k": k, "status": "no_cash"}); continue
            n = buy(size, r["p_entry"], depth, fee, tx)
            cash -= size
            open_pos[k] = {"n": n, "cost": size}
            heapq.heappush(heap, (r[f"ts_exit_{tag}"].value, 0, k))
        else:
            pos = open_pos.pop(k)
            out = sell(pos["n"], r[f"p_exit_{tag}"], r[f"d_exit_{tag}"], fee, tx)
            cash += out
            pnl = out - pos["cost"]
            trades.append({"k": k, "status": "traded", "size": pos["cost"], "pnl": pnl, "ret": pnl / pos["cost"],
                           "reason": r[f"reason_{tag}"], "ts": pd.Timestamp(tsv)})
            eq = cash + sum(v["cost"] for v in open_pos.values())
            curve.append((pd.Timestamp(tsv), eq))
            if gate and halt and eq < day_open * (1 - C.DAILY_LOSS):
                halted = True
    T = pd.DataFrame(trades)
    tr = T[T.status == "traded"] if len(T) else T
    eq = np.array([C.START_CASH] + [e for _, e in curve])
    peak = np.maximum.accumulate(eq)
    return {"final": float(cash), "ret_pct": 100 * (cash / C.START_CASH - 1), "n_traded": int(len(tr)),
            "n_wanted": int(take.sum()), "turnover": float(tr["size"].sum()) if len(tr) else 0.0,
            "mean_ret": float(tr.ret.mean()) if len(tr) else np.nan,
            "median_ret": float(tr.ret.median()) if len(tr) else np.nan,
            "win_rate": float((tr.pnl > 0).mean()) if len(tr) else np.nan,
            "max_dd_pct": float(100 * ((peak - eq) / peak).max()),
            "wipeouts": int((tr.ret < -0.9).sum()) if len(tr) else 0,
            "status": T.status.value_counts().to_dict() if len(T) else {}, "trades": T}
