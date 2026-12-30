"""Does the LLM add ranking skill on top of the risk model and the similar launches? Period-2 test sample, equal-weight rank average."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from config import ROOT as R

X = pd.read_parquet(R / "period2" / "final_scored.parquet"); E = X[X.el & X.p_llm.notna()].reset_index(drop=True)
a = rankdata(E.p_collapse) + rankdata(E.p_knn); b = a + rankdata(E.p_llm)
day = E.ts_dec.dt.floor("D").to_numpy(); rows = [np.where(day == k)[0] for k in np.unique(day)]      # whole days are resampled
rng = np.random.default_rng(0); d = []
for _ in range(2000):
    i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
    if E.y[i].nunique() == 2:
        d.append(roc_auc_score(E.y[i], b[i]) - roc_auc_score(E.y[i], a[i]))
lo, hi = np.percentile(d, [2.5, 97.5]); m, l = roc_auc_score(E.y, a), roc_auc_score(E.y, b)
print(f"{len(E)} tokens: model + similar launches {m:.3f}, + LLM {l:.3f}, change {l - m:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}, days resampled)")
