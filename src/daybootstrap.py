"""Day-clustered bootstrap of per-trade returns for the final-block arms, both periods.
Resamples whole decision days with replacement; reports mean, trimmed mean (trades above the period's 99th-percentile return dropped, same cutoff for every arm) and median per arm, plus
paired arm differences, with 95% intervals."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from baselines import rules

from config import ROOT


def arms(X, th):
    m = (X.p_collapse <= th["p_collapse"]).to_numpy(); k = (X.p_knn <= th["p_knn"]).to_numpy()
    l = (X.p_llm <= th["p_llm"]).fillna(False).to_numpy()
    return {"buy everything + gate": np.ones(len(X), bool), "rule checklist": rules(X), "risk model": m,
            "neighbours": k, "LLM": l, "veto (model AND LLM)": m & l}


CUT = None   # 99th percentile of all eligible returns in the period: trades above it are the whale tail


def trim(r):
    return r[r <= CUT].mean()


def main(B=2000):
    rows = []
    for per, d in (("p1", "period1"), ("p2", "period2")):
        X = pd.read_parquet(ROOT / d / "final_scored.parquet"); th = json.load(open(ROOT / d / "final_thresholds.json"))
        X["day"] = pd.to_datetime(X.ts_dec).dt.floor("D")
        A = arms(X, th); el = X.el.to_numpy() & X.ret.notna().to_numpy()
        global CUT; CUT = np.quantile(X.ret[el], 0.99)
        days = X.day.unique(); rng = np.random.default_rng(0)
        idx = {dd: np.where((X.day == dd).to_numpy())[0] for dd in days}
        stats = {n: [] for n in A}; diffs = {"risk model - buy everything": [], "veto - LLM": [], "veto - risk model": [], "LLM - risk model": []}
        for b in range(B + 1):
            ii = np.arange(len(X)) if b == 0 else np.concatenate([idx[dd] for dd in rng.choice(days, len(days))])
            v = {}
            for n, t in A.items():
                r = X.ret.to_numpy()[ii][(t & el)[ii]]
                v[n] = (r.mean(), trim(r), np.median(r)) if len(r) > 5 else (np.nan,) * 3
                stats[n].append(v[n])
            for dn, (a, c) in {"risk model - buy everything": ("risk model", "buy everything + gate"), "veto - LLM": ("veto (model AND LLM)", "LLM"),
                               "veto - risk model": ("veto (model AND LLM)", "risk model"), "LLM - risk model": ("LLM", "risk model")}.items():
                diffs[dn].append(np.subtract(v[a], v[c]))
        for n, s in {**stats, **diffs}.items():
            s = np.array(s); pt, bs = s[0], s[1:]
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            rows.append(dict(period=per, days=len(days), quantity=n, mean=pt[0], mean_lo=lo[0], mean_hi=hi[0], trim=pt[1], trim_lo=lo[1], trim_hi=hi[1],
                             median=pt[2], median_lo=lo[2], median_hi=hi[2]))
    R = pd.DataFrame(rows); R.to_csv(ROOT / "period1" / "day_bootstrap.csv", index=False)
    pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
