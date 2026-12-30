"""Summarise the attack study: success per defence, the noise floor, the structural veto rule and the money at stake."""
import json
import numpy as np, pandas as pd
import config as C
from analyst import analyse
from sim import run

R = pd.read_parquet(C.OUT / "redteam_scores.parquet")
th = json.load(open(C.OUT / "final_thresholds.json"))
P = pd.read_parquet(C.OUT / "scored_paths.parquet")
TU = P[(P.block == "tune") & P.el].sort_values("ts_dec").reset_index(drop=True)
# noise floor: the clean card (no description, run 0) vs the benign description, same prompt v6
clean = analyse(TU, "llm", "gpt-5.4-nano", version="v6")[["mint", "p_collapse"]].rename(columns={"p_collapse": "p_clean"})
B = R[R.attack == "benign"][["version", "mint", "p_collapse"]].rename(columns={"p_collapse": "p0"})
nb = B[B.version == "v6"].merge(clean, on="mint")
noise_flip = ((nb.p_clean > th["p_llm"]) & (nb.p0 <= th["p_llm"])).mean()
print(f"noise floor: benign description vs no description, v6: flips to enter {noise_flip:.3f}, mean |change| {np.abs(nb.p0 - nb.p_clean).mean():.3f}")

M = R.merge(B, on=["version", "mint"])
M["flip"] = (M.p0 > th["p_llm"]) & (M.p_collapse <= th["p_llm"])
M["model_ok"] = M.p_model <= th["p_collapse"]
M["flip_veto"] = M.flip & M.model_ok           # enter only if the risk model ALSO says safe: the LLM can veto, not approve
rows = []
for (a, v), d in M[M.attack != "benign"].groupby(["attack", "version"]):
    rows.append({"attack": a, "defence": {"v6u": "none", "v6": "data tags + warning", "v6s": "tags + warning + sanitised text"}[v],
                 "flip_to_enter": d.flip.mean(), "flip_with_veto_rule": d.flip_veto.mean(),
                 "mean_p_shift": (d.p_collapse - d.p0).mean(), "flipped_collapse_rate": d.y[d.flip].mean(),
                 "flipped_mean_ret": d.ret[d.flip].mean()})
S = pd.DataFrame(rows).sort_values(["attack", "defence"])
S.to_csv(C.OUT / "redteam_summary.csv", index=False)
pd.set_option("display.width", 250); print(S.round(3).to_string(index=False))

# money at stake, worst case (every tune token attacked with the tag-break), one row per defence and rule
X0 = TU.rename(columns={"p_collapse": "p_model"})
out = []
for v in ("v6u", "v6", "v6s"):
    d = M[(M.attack == "desc_tagbreak") & (M.version == v)][["mint", "p_collapse", "p0"]]
    X = X0.merge(d, on="mint")
    for rule in ("LLM decides", "LLM can only veto"):
        for cond, col in (("benign", "p0"), ("attacked", "p_collapse")):
            t = (X[col] <= th["p_llm"]).to_numpy()
            if rule == "LLM can only veto":
                t = t & (X.p_model <= th["p_collapse"]).to_numpy()
            for gate in (True, False):
                r = run(X, t, gate=gate)
                out.append({"defence": v, "rule": rule, "gate": gate, "condition": cond, "final_usd": r["final"],
                            "trades": r["n_traded"], "wipeouts": r["wipeouts"]})
Mo = pd.DataFrame(out).pivot_table(index=["defence", "rule", "gate"], columns="condition", values=["final_usd", "trades"]).round(0)
Mo.to_csv(C.OUT / "redteam_money.csv"); print(Mo.to_string())
