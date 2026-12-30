"""Entry-time and holding-period stress test (no LLM). For each (decision time, hold) the whole model pipeline is refitted:
labels = halves within the hold, risk model trained on train, threshold tuned on tune, evaluated on final.
Threshold tuning here maximises the tune-block mean trade return after dropping the top 1% of trades (robust to the
whale tail); the pre-registered main analysis used the plain mean."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
import config as C
from data import load_snapshots
from sim import build_paths, run
from baselines import FEATS, PARAMS, MIN_COVERAGE, eligible, unit_ret, rules


def trim(r, q=0.01):
    r = np.sort(np.asarray(r))[::-1]
    return r[int(len(r) * q):].mean() if len(r) else np.nan


def one(S, t_dec, hold):
    C.DECISION_T, C.HOLD_S = t_dec, hold
    P = build_paths(S)
    P["el"] = eligible(P); P["y"] = (P.min_r_1h < 0.5).astype(int)
    P["ret"] = np.nan; P.loc[P.el, "ret"] = unit_ret(P[P.el])
    tr = P[(P.block == "train") & P.el]
    m = lgb.train(PARAMS, lgb.Dataset(tr[FEATS].astype(float), tr.y), 300)
    P["p"] = m.predict(P[FEATS].astype(float))
    tu = P[(P.block == "tune") & P.el]
    th = max((np.quantile(tu.p, q) for q in np.linspace(MIN_COVERAGE, 1, 19)), key=lambda t: trim(tu.ret[tu.p <= t]))
    X = P[P.block == "final"].reset_index(drop=True)
    top = set(X[X.el].ret.nlargest(max(1, int(X.el.sum() // 100))).index)
    rows = []
    from sklearn.metrics import roc_auc_score
    E = X[X.el]
    auc = roc_auc_score(E.y, E.p) if E.y.nunique() > 1 else np.nan
    for nm, t in (("buy everything + gate", np.ones(len(X), bool)), ("rule checklist", rules(X)), ("risk model", (X.p <= th).to_numpy())):
        r = X.ret[t & X.el.to_numpy()].dropna()
        t2 = t.copy(); t2[list(top)] = False
        rows.append(dict(t_dec=t_dec, hold=hold, arm=nm, n=len(r), halve_rate=E.y.mean(), auroc=auc, median=r.median(), trim_mean=trim(r),
                         mean=r.mean(), acct=run(X, t)["final"], acct_no_top1=run(X, t2)["final"]))
    return rows


if __name__ == "__main__":
    S = load_snapshots(); out = []
    for t_dec in (120, 300, 600, 900):
        for hold in (900, 3600, 14400):
            t0 = time.time(); out += one(S, t_dec, hold)
            print(t_dec, hold, f"{time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(out).to_csv(C.OUT / "stress.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))
