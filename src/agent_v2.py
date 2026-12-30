"""Agent decision-layer upgrades (period 2, all eligible tokens, model layer; LLM veto layered on the 1,500-token LLM sample).
Declared before running (12 Dec 2026):
  I1 expected-value head: LightGBM regression on returns clipped at the train 99th percentile; trade if predicted value >= a
     threshold chosen on tune from {top 1,2,5,10,20,50% of predictions, never}; objective = tune mean of clipped returns.
  I2 walk-forward: refit the collapse classifier every final-block day on every token whose exit was known before that day
     (2 h embargo), threshold = the frozen tune quantile of the risk model.
  I3 self-check circuit breaker: the agent records the outcome of each of its own trades once the exit is public; it skips new
     entries while the mean clipped return of its trades closed in the past 24 h is below 0 (needs >= 5 closed trades, else trade).
  I4 = I1 + I3.   I5 = I2 + I3.
Scored on final: account (raw and without the top-1% tokens), per-trade mean and trimmed mean with a day-clustered bootstrap."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
os.environ.setdefault("DATASET", "p2")
import numpy as np, pandas as pd, lightgbm as lgb
import config as C
from baselines import FEATS, PARAMS
from sim import run
from launch_eval import dayboot

P = pd.read_parquet(C.OUT / "scored_paths.parquet").sort_values("ts_entry").reset_index(drop=True)
th = json.load(open(C.OUT / "final_thresholds.json"))
TR, TU = P[(P.block == "train") & P.el], P[(P.block == "tune") & P.el]
FI = P[P.block == "final"].reset_index(drop=True)
CLIP = TR.ret.quantile(.99)
P["retc"] = P.ret.clip(upper=CLIP); FI["retc"] = FI.ret.clip(upper=CLIP)
print(f"clip at train 99th pct: {CLIP:.2f}; final tokens {len(FI)}, eligible {int(FI.el.sum())}")

# --- I1 expected-value head
RP = dict(PARAMS, objective="huber", alpha=1.0); RP.pop("is_unbalance", None)
reg = lgb.train(RP, lgb.Dataset(TR[FEATS].astype(float), TR.ret.clip(upper=CLIP)), 300)
ptu = reg.predict(TU[FEATS].astype(float)); FI["ev"] = reg.predict(FI[FEATS].astype(float))
cands = {f"top {q:.0%}": np.quantile(ptu, 1 - q) for q in (.01, .02, .05, .1, .2, .5)}
score = {k: TU.ret.clip(upper=CLIP)[ptu >= v].mean() for k, v in cands.items()}
best = max(score, key=score.get)
ev_th = cands[best] if score[best] > 0 else np.inf
print("I1 tune clipped mean by cut:", {k: round(v, 3) for k, v in score.items()}, "-> chosen:", best if np.isfinite(ev_th) else "never trade")

# --- I2 walk-forward daily refit of the collapse classifier
q_frozen = (TU.p_collapse <= th["p_collapse"]).mean()
FI["p_wf"] = np.nan
for d in sorted(FI.ts_entry.dt.floor("D").unique()):
    known = P[P.el & (P.ts_exit_s < d - pd.Timedelta(hours=2)) & P.block.isin(["train", "tune", "final"])]
    m = lgb.train(PARAMS, lgb.Dataset(known[FEATS].astype(float), known.y), 300)
    idx = FI.ts_entry.dt.floor("D") == d
    FI.loc[idx, "p_wf"] = m.predict(FI.loc[idx, FEATS].astype(float))
    # threshold: same coverage as the frozen model on its own most recent 7 known days
    rec = known[known.ts_entry >= known.ts_entry.max() - pd.Timedelta(days=7)]
    FI.loc[idx, "wf_th"] = np.quantile(m.predict(rec[FEATS].astype(float)), q_frozen)
print("I2 refit days:", FI.ts_entry.dt.floor("D").nunique())


def breaker(take):
    """Self-check: skip while the agent's own trades closed in the last 24 h average below 0 (clipped)."""
    out = take.copy(); closed = []   # (exit time, clipped return)
    for k in np.where(take)[0]:
        t = FI.ts_entry[k]
        rec = [r for (te, r) in closed if t - pd.Timedelta(hours=24) <= te <= t]
        if len(rec) >= 5 and np.mean(rec) < 0:
            out[k] = False; continue
        if FI.el[k]:
            closed.append((FI.ts_exit_s[k], FI.retc[k]))
    return out


el = FI.el.to_numpy()
base = (FI.p_collapse <= th["p_collapse"]).to_numpy()
i1 = (FI.ev >= ev_th).to_numpy()
i2 = (FI.p_wf <= FI.wf_th).to_numpy()
ARMS = {"z never trade": np.zeros(len(FI), bool), "b buy everything": np.ones(len(FI), bool), "d risk model (current agent)": base,
        "I1 expected-value head": i1, "I2 walk-forward refit": i2, "I3 risk model + self-check breaker": breaker(base),
        "I4 EV head + breaker": breaker(i1), "I5 walk-forward + breaker": breaker(i2)}
cut = FI.ret[FI.el].quantile(.99); notail = (FI.ret < cut).to_numpy() | ~el
FI["day"] = FI.ts_entry.dt.floor("D")
rows = []
for nm, t in ARMS.items():
    r, r2 = run(FI, t), run(FI, t & notail)
    T = r["trades"]; T = T[T.status == "traded"] if len(T) else T
    d = dict(arm=nm, wanted=int((t & el).sum()), trades=r["n_traded"], final_usd=r["final"], final_usd_no_top1=r2["final"],
             max_dd=r["max_dd_pct"], wipeouts=r["wipeouts"])
    if len(T) >= 10:
        rr = T.ret.to_numpy(); dd = FI.day.to_numpy()[T.k.astype(int)]
        d.update(mean=rr.mean(), mean_ci=tuple(np.round(dayboot(rr, dd), 3)), trimmed=np.where(rr <= cut, rr, np.nan).__array__().astype(float),
                 median=np.median(rr), win=(rr > 0).mean())
        tr_ = d.pop("trimmed"); d["trimmed"] = np.nanmean(tr_); d["trimmed_ci"] = tuple(np.round(dayboot(tr_, dd), 3))
    rows.append(d)
R = pd.DataFrame(rows); R.to_csv(C.OUT / "agent_v2_arms.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
FI[["mint", "ts_entry", "el", "ret", "p_collapse", "ev", "p_wf", "wf_th"]].to_parquet(C.OUT / "agent_v2_scores.parquet")
