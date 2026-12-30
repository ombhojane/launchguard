"""Fail if anything after the decision time can change the card, or anything after an action changes it."""
import numpy as np, pandas as pd
import config as C
from card import card
from data import load_snapshots
from sim import build_paths

S = load_snapshots()
rng = np.random.default_rng(0)
mints = rng.choice(S.mint.unique(), 300, replace=False)
S = S[S.mint.isin(mints)].copy()
bad = 0
for m in mints:
    g = S[S.mint == m]
    t_d = g.t[g.t >= C.DECISION_T].min() if (g.t >= C.DECISION_T).any() else C.DECISION_T
    base = card(g, t_d)
    poisoned = g.copy()
    fut = poisoned.t > t_d
    for c in ["price_usd", "depth", "volume_5m", "volume_1h", "buys_5m", "sells_5m", "market_cap_usd"]:
        poisoned.loc[fut, c] = 1e12                       # corrupt the future
    poisoned.loc[fut, "dex_id"] = "poison"
    a, b = card(poisoned, t_d), card(g[g.t <= t_d], t_d)
    for k in base:
        for other in (a, b):
            if not (base[k] == other[k] or (pd.isna(base[k]) and pd.isna(other[k]))):
                bad += 1
assert bad == 0, f"LEAK: {bad} card fields changed when the future changed"
# path-level: corrupting everything after the decision snapshot must leave the card columns of build_paths unchanged
sub = S[S.mint.isin(mints)].copy()
P0 = build_paths(sub)
dec = sub.merge(P0[["mint", "t_dec"]], on="mint")
fut = (dec.t > dec.t_dec).to_numpy()
sub2 = sub[sub.mint.isin(P0.mint)].copy()
sub2.loc[fut, ["volume_5m", "buys_5m", "sells_5m", "market_cap_usd"]] = 1e12
P1 = build_paths(sub2)
from card import CARD
pd.testing.assert_frame_equal(P0[CARD].reset_index(drop=True), P1[CARD].reset_index(drop=True))
print(f"leakage test passed: {len(mints)} tokens, {len(P0)} with paths, card unchanged under future corruption")
