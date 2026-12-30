"""Prompt iteration on the TUNE block only. dev = 200 tokens used to compare versions; check = the other tune
tokens, used once to confirm the chosen version. The final block is never touched here."""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import config as C
from analyst import analyse
from memory import KNN

PRICE = {"gpt-5.4-nano": (0.20, 1.25), "gpt-5.4-mini": (0.75, 4.50)}
model = sys.argv[5] if len(sys.argv) > 5 else "gpt-5.4-nano"
split = sys.argv[1]                     # dev | check
versions = sys.argv[2].split(",")
arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["llm", "full"]
run_id = int(sys.argv[4]) if len(sys.argv) > 4 else 0
P = pd.read_parquet(C.OUT / "scored_paths.parquet")
TU = P[(P.block == "tune") & P.el].reset_index(drop=True)
dev_idx = TU.sample(200, random_state=11).index
T = (TU.loc[dev_idx] if split == "dev" else TU.drop(dev_idx)).sort_values("ts_dec").reset_index(drop=True)
knn = KNN()
T["p_knn"] = [knn.score(r, 8) for r in T.to_dict("records")]
rng = np.random.default_rng(0)


def evaluate(name, p, extra=None):
    ok = ~np.isnan(p)
    y, ret, pp = T.y.values[ok], T.ret.values[ok], p[ok]
    auc = roc_auc_score(y, pp)
    bs = []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], pp[i]))
    o = np.argsort(pp + 1e-9 * rng.random(len(pp)))
    k = max(1, int(0.2 * len(o)))
    return {"scorer": name, "n": int(ok.sum()), "AUROC": auc, "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975),
            "safest20%_collapse": y[o[:k]].mean(), "safest20%_mean_ret": ret[o[:k]].mean(),
            "safest20%_wipeouts": int((ret[o[:k]] < -.9).sum()), "distinct_values": len(np.unique(pp)), **(extra or {})}


rows = [evaluate("risk model (no LLM)", T.p_collapse.values), evaluate("8 similar launches (no LLM)", T.p_knn.values)]
for v in versions:
    for arm in arms:
        t = time.time(); A = analyse(T, arm, model, version=v, run_id=run_id); dt = time.time() - t
        M = T[["mint"]].merge(A, on="mint", how="left")
        cost = (A.in_tok.sum() * PRICE[model][0] + A.out_tok.sum() * PRICE[model][1]) / 1e6
        rows.append(evaluate(f"{model} {v} {arm} r{run_id}", M.p_collapse.values.astype(float),
                             {"invalid": int(M.p_collapse.isna().sum()), "in_tok": A.in_tok.mean(), "out_tok": A.out_tok.mean(),
                              "usd": cost, "wall_s": dt}))
        M.assign(y=T.y, ret=T.ret, p_model=T.p_collapse, p_knn=T.p_knn).to_csv(C.OUT / f"iter_{split}_{v}_{arm}_r{run_id}{'' if model == 'gpt-5.4-nano' else '_' + model}.csv", index=False)
R = pd.DataFrame(rows)
R.to_csv(C.OUT / f"iter_{split}_{'_'.join(versions)}.csv", index=False)
pd.set_option("display.width", 250)
print(f"{split}: {len(T)} tokens, collapse base rate {T.y.mean():.2f}, mean trade return {T.ret.mean():+.3f}")
print(R.round(3).to_string(index=False))
