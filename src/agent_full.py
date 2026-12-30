"""Full agent (period 2): risk model, LLM analyst (gpt-5.4-nano v6, cached), veto rule, each with and without the self-check
circuit breaker. Scored on the 1,500-token LLM samples of tune and final (final: 3 LLM runs). No new API calls."""
import json, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("DATASET", "p2")
import numpy as np, pandas as pd
import config as C
from sim import run
from launch_eval import dayboot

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


rows = []
for blk, rids in (("tune", (0,)), ("final", (0, 1, 2))):
    for rid in rids:
        L = llm(rid)
        X = P[(P.block == blk) & P.mint.isin(L)].reset_index(drop=True)
        X = X[X.d_entry > 0].reset_index(drop=True)
        X["p_llm"] = X.mint.map(L); X["day"] = X.ts_entry.dt.floor("D")
        m, l = (X.p_collapse <= th["p_collapse"]).to_numpy(), (X.p_llm <= th["p_llm"]).to_numpy()
        cut = X.ret[X.el].quantile(.99); nt = (X.ret < cut).to_numpy() | ~X.el.to_numpy()
        arms = {"never trade": np.zeros(len(X), bool), "buy everything": np.ones(len(X), bool), "risk model": m, "LLM": l, "veto (model AND LLM)": m & l}
        for nm, t in list(arms.items()):
            if nm not in ("never trade", "buy everything"):
                arms[nm + " + breaker"] = breaker(X, t)
        for nm, t in arms.items():
            r, r2 = run(X, t), run(X, t & nt)
            T = r["trades"]; T = T[T.status == "traded"] if len(T) else T
            d = dict(block=blk, llm_run=rid, arm=nm, tokens=len(X), trades=r["n_traded"], final_usd=r["final"], no_top1_usd=r2["final"], max_dd=r["max_dd_pct"])
            if len(T) >= 10:
                rr = T.ret.to_numpy(); dd = X.day.to_numpy()[T.k.astype(int)]; tr_ = np.where(rr <= cut, rr, np.nan)
                lo, hi = dayboot(tr_, dd)
                d.update(trimmed=np.nanmean(tr_), trimmed_lo=lo, trimmed_hi=hi, win=(rr > 0).mean())
            rows.append(d)
R = pd.DataFrame(rows); R.to_csv(C.OUT / "agent_full_arms.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
S = R[R.block == "final"].groupby("arm")[["trades", "final_usd", "no_top1_usd", "max_dd", "trimmed"]].mean()
print("\nfinal block, mean over 3 LLM runs:"); print(S.round(3).sort_values("no_top1_usd", ascending=False).to_string())
