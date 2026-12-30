"""Evidence from EARLIER launches only (train block): a regularity briefing and nearest-neighbour retrieval.
Both are built once from the train block, which ends before the tune and final blocks begin."""
from __future__ import annotations
import numpy as np, pandas as pd
import config as C

KNN_FEATS = ["r_now", "r_max", "r_min", "depth_now", "depth_ratio", "vol5m", "buys5m", "sells5m", "buy_share",
             "mcap", "trade_count_pre", "creator_past_rugs", "dev_buy_pct_corrected", "initial_top10_pct_corrected"]
BRIEF_FEATS = {"buys5m": "number of buys in the last 5 minutes", "r_now": "price run-up since the first observation",
               "vol5m": "5-minute trading volume", "depth_now": "pool depth", "buy_share": "share of trades that are buys",
               "trade_count_pre": "trades on the launchpad before the move", "mcap": "market value",
               "creator_past_rugs": "creator's earlier tokens flagged as rug pulls"}


def train_pool() -> pd.DataFrame:
    P = pd.read_parquet(C.OUT / "scored_paths.parquet")
    return P[(P.block == "train") & P.el].reset_index(drop=True)


def briefing(T: pd.DataFrame | None = None) -> str:
    T = train_pool() if T is None else T
    base = T.y.mean()
    lines = [f"Evidence from {len(T):,} earlier launches in this market (same rules: entry five minutes after the move): "
             f"{base:.0%} fell below half their price within the hour. Collapse rates by quintile:"]
    for f, label in BRIEF_FEATS.items():
        x = T[f]
        if x.nunique() < 5:
            lo, hi = T.y[x <= 0].mean(), T.y[x > 0].mean()
            lines.append(f"- {label}: none {lo:.0%}, one or more {hi:.0%}")
            continue
        q = pd.qcut(x.rank(method="first"), 5, labels=False)
        r = T.y.groupby(q).mean()
        lines.append(f"- {label}: lowest fifth {r.iloc[0]:.0%}, middle {r.iloc[2]:.0%}, highest fifth {r.iloc[4]:.0%}")
    lines.append("These patterns can be counter-intuitive: in this market, heavy early buying and big early run-ups often precede a dump.")
    return "\n".join(lines)


class KNN:
    def __init__(self, T: pd.DataFrame | None = None):
        self.T = train_pool() if T is None else T
        X = self.T[KNN_FEATS].astype(float)
        self.sorted = {f: np.sort(X[f].dropna().to_numpy()) for f in KNN_FEATS}
        self.Z = self._z(X)

    def _z(self, X):
        """percentile rank against the train pool; missing -> 0.5"""
        Z = np.column_stack([np.searchsorted(self.sorted[f], X[f].to_numpy(), side="right") / max(1, len(self.sorted[f]))
                             for f in KNN_FEATS])
        Z[np.isnan(X.to_numpy())] = 0.5
        return Z

    def neighbours(self, row: dict, k: int) -> pd.DataFrame:
        z = self._z(pd.DataFrame([{f: row.get(f, np.nan) for f in KNN_FEATS}]).astype(float))
        d = np.sqrt(((self.Z - z) ** 2).sum(1))
        idx = np.argsort(d)[:k]
        out = self.T.iloc[idx].copy(); out["dist"] = d[idx]
        return out

    def score(self, row: dict, k: int) -> float:
        return float(self.neighbours(row, k).y.mean())


def render_neighbours(nb: pd.DataFrame) -> str:
    L = []
    for i, r in enumerate(nb.itertuples(), 1):
        L.append(f"  {i}. run-up x{r.r_now:.2f}, depth ${r.depth_now:,.0f}, 5-min volume ${r.vol5m:,.0f}, buys {int(r.buys5m)}, "
                 f"sells {int(r.sells5m)}, market value ${r.mcap:,.0f}, launchpad trades {int(r.trade_count_pre)}, "
                 f"creator rug flags {int(r.creator_past_rugs) if r.creator_past_rugs == r.creator_past_rugs else 'unknown'}"
                 f"  ->  {'HALVED within the hour' if r.y else 'did not halve'}; lowest price in the hour x{r.min_r_1h:.2f}, "
                 f"after 1 h x{r.end_r_1h:.2f}")
    return "Most similar earlier launches (from before this token's date):\n" + "\n".join(L)
