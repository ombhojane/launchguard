"""Whale-buy tail in period 2: frequency, timing, share of gains, predictability at entry, and arm results without it."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from baselines import FEATS, PARAMS, rules
from sim import run

from config import ROOT as R
WH = 500   # SOL; about 6x the SOL side of a fresh pool (85 SOL)
st = pd.read_parquet(R / "period2/pool_stats.parquet")
P = pd.read_parquet(R / "period2/scored_paths.parquet").merge(st, on="mint", how="left")
P["whale_any"] = P.max_swap_sol >= WH
P["whale_pre"] = P.max_swap_sol_5m >= WH          # before the decision: visible in the card
P["whale_hold"] = P.max_swap_sol_hold >= WH       # during the hold: the future event
E = P[P.el & P.ret.notna()]
out = {"tokens": len(P), "whale_any": P.whale_any.mean(), "whale_pre": P.whale_pre.mean(), "whale_hold": P.whale_hold.mean(),
       "median_t_max_swap_s_whale": P.t_max_swap[P.whale_any].median()}
pos = E.ret.clip(lower=0)
out["share_of_gains_from_whale_hold_tokens"] = pos[E.whale_hold].sum() / pos.sum()
out["share_of_top1pct_trades_that_are_whale_hold"] = E.whale_hold[E.ret >= E.ret.quantile(.99)].mean()
out["ret_median_whale_hold"] = E.ret[E.whale_hold].median(); out["ret_mean_whale_hold"] = E.ret[E.whale_hold].mean()
out["ret_mean_no_whale_hold"] = E.ret[~E.whale_hold].mean(); out["ret_median_no_whale_hold"] = E.ret[~E.whale_hold].median()
# predictability of a whale during the hold from what is known at entry
tr, fi = E[E.block == "train"], E[E.block == "final"]
m = lgb.train(PARAMS, lgb.Dataset(tr[FEATS].astype(float), tr.whale_hold.astype(int)), 300)
out["auroc_predict_whale_hold"] = roc_auc_score(fi.whale_hold, m.predict(fi[FEATS].astype(float)))
out["whale_hold_rate_final"] = fi.whale_hold.mean()
pr = m.predict(fi[FEATS].astype(float)); top = pr >= np.quantile(pr, .99)
out["whale_hold_rate_in_top1pct_predicted"] = fi.whale_hold[top].mean()
# whale rate among risk-model picks vs all
th = json.load(open(R / "period2/risk_model_meta.json"))["threshold"]
out["whale_hold_rate_risk_model_picks"] = fi.whale_hold[fi.p_collapse <= th].mean()
w = pd.read_parquet(R / "raw/period2/whale_wallets.parquet")
out["whale_wallets"] = len(w); out["wallets_in_2plus_pools"] = int((w.pools >= 2).sum()); out["top_wallet_pools"] = int(w.pools.max())
out["sol_in_whale_swaps_total"] = float(w.sol.sum())
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(R / "period2/whale_tail.json", "w"), indent=1, default=float)
# arms on the final block without tokens that receive a whale during the hold
X = P[P.block == "final"].reset_index(drop=True)
rows = []
for nm, t in (("buy everything + gate", np.ones(len(X), bool)), ("rule checklist", rules(X)), ("risk model", (X.p_collapse <= th).to_numpy())):
    keep = ~X.whale_hold.fillna(False).to_numpy()
    r = X.ret[t & keep & X.el.to_numpy()].dropna()
    rows.append(dict(arm=nm, n=len(r), mean=r.mean(), median=r.median(), acct_all=run(X, t)["final"], acct_no_whale=run(X, t & keep)["final"]))
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.to_csv(R / "period2/arms_no_whale.csv", index=False)
