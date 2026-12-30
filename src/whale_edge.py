"""Is the whale tail an exploitable edge? Pre-specified test: model of P(whale >= 500 SOL during the hold) trained on train,
buy-threshold (top q of predicted probability) chosen on tune by trimmed mean (trades above the tune 99th pct dropped),
evaluated once on final with a day-clustered bootstrap. Also: whale-during-hold rate given a whale before entry."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from baselines import FEATS, PARAMS
from sim import run

from config import ROOT as R
st = pd.read_parquet(R / "period2/pool_stats.parquet")
P = pd.read_parquet(R / "period2/scored_paths.parquet").merge(st, on="mint", how="left")
P["wh"] = (P.max_swap_sol_hold >= 500).astype(int); P["wpre"] = P.max_swap_sol_5m >= 500
E = P[P.el & P.ret.notna()]
print("P(whale in hold | whale before entry) =", round(E.wh[E.wpre].mean(), 3), " | no whale before:", round(E.wh[~E.wpre].mean(), 3))
F2 = FEATS + ["n_traders_5m", "max_swap_sol_5m"]        # both are known at entry (swaps up to 300 s)
for feats, name in ((FEATS, "card"), (F2, "card + swap stats at entry")):
    tr = E[E.block == "train"]; m = lgb.train(PARAMS, lgb.Dataset(tr[feats].astype(float), tr.wh), 300)
    P["pw"] = m.predict(P[feats].astype(float)); E2 = P[P.el & P.ret.notna()]
    tu, fi = E2[E2.block == "tune"], E2[E2.block == "final"]
    cut = tu.ret.quantile(.99)
    best = max((.005, .01, .02, .05, .1, .2), key=lambda q: tu.ret[(tu.pw >= tu.pw.quantile(1 - q)) & (tu.ret <= cut)].mean())
    thr = tu.pw.quantile(1 - best)
    pick = fi[fi.pw >= thr]
    days = pd.to_datetime(fi.ts_dec).dt.floor("D"); pd_ = pd.to_datetime(pick.ts_dec).dt.floor("D")
    rng = np.random.default_rng(0); ud = days.unique(); bs = []
    for _ in range(2000):
        dd = rng.choice(ud, len(ud)); r = np.concatenate([pick.ret[pd_ == d].to_numpy() for d in dd])
        bs.append((r.mean(), np.median(r)) if len(r) else (np.nan, np.nan))
    bs = np.array(bs)
    X = P[P.block == "final"].reset_index(drop=True); take = ((X.pw >= thr) & X.el).to_numpy()
    fcut = fi.ret.quantile(.99)
    print(f"[{name}] AUROC final {roc_auc_score(fi.wh, fi.pw):.3f}; tune-chosen top {best:.1%}; final picks {len(pick)}; whale rate {pick.wh.mean():.3f}")
    print(f"   mean {pick.ret.mean():.3f} CI {np.nanpercentile(bs[:,0],2.5):.3f}..{np.nanpercentile(bs[:,0],97.5):.3f}; median {pick.ret.median():.3f} "
          f"CI {np.nanpercentile(bs[:,1],2.5):.3f}..{np.nanpercentile(bs[:,1],97.5):.3f}; share of picks returning -90% or worse {(pick.ret<=-.9).mean():.2f}; "
          f"trimmed mean {pick.ret[pick.ret<=fcut].mean():.3f}; account {run(X, take)['final']:.0f}")
