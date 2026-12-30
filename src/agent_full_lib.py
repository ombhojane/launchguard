"""Shared pieces of agent_full.py for figures (same thresholds, breaker and sample)."""
import json, os
os.environ.setdefault("DATASET", "p2")
import numpy as np, pandas as pd
import config as C

P = pd.read_parquet(C.OUT / "scored_paths.parquet").sort_values("ts_entry").reset_index(drop=True)
th = json.load(open(C.OUT / "final_thresholds.json"))
CLIP = P[(P.block == "train") & P.el].ret.quantile(.99)


def llm(rid):
    d = {}
    for line in open(C.OUT / f"llm_gpt-5.4-nano_v6_llm_r{rid}.jsonl"):
        r = json.loads(line)
        try:
            v = json.loads(r["raw"]).get("p_collapse")
        except Exception:
            v = None
        if v is not None:
            d[r["mint"]] = float(v)
    return d


def breaker(X, take):
    out = take.copy(); closed = []; retc = X.ret.clip(upper=CLIP).to_numpy()
    for k in np.where(take)[0]:
        t = X.ts_entry[k]; rec = [r for te, r in closed if t - pd.Timedelta(hours=24) <= te <= t]
        if len(rec) >= 5 and np.mean(rec) < 0:
            out[k] = False; continue
        if X.el[k]:
            closed.append((X.ts_exit_s[k], retc[k]))
    return out


def final_sample(rid, blk="final"):
    L = llm(rid)
    X = P[(P.block == blk) & P.mint.isin(L)].reset_index(drop=True)
    X = X[X.d_entry > 0].reset_index(drop=True)
    X["p_llm"] = X.mint.map(L)
    m, l = (X.p_collapse <= th["p_collapse"]).to_numpy(), (X.p_llm <= th["p_llm"]).to_numpy()
    cut = X.ret[X.el].quantile(.99); nt = (X.ret < cut).to_numpy() | ~X.el.to_numpy()
    return X, m, l, nt
