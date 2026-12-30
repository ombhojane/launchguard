"""Second-period replication, following docs/plan_period2.md. Run with DATASET=p2.
Steps: paths + baselines (risk model, thresholds) -> LLM on tune sample (thresholds, H1) -> final sample (arms, 3 runs)
-> red team on final eligible sample -> transfer of period-1 artefacts."""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import config as C
assert C.DATASET == "p2", "run with DATASET=p2"
import baselines
from analyst import analyse
from memory import KNN
from sim import build_paths, run
from baselines import rules, stats
from final_eval import tune_threshold
from redteam import ATTACKS

MODEL, SEED, NMAX = "gpt-5.4-nano", 2026, 1500


def sample(X, n=NMAX):
    return X.sample(min(n, len(X)), random_state=SEED).sort_values("ts_dec").reset_index(drop=True)


def main(steps=("base", "tune", "final", "redteam", "transfer")):
    log = {}
    if "base" in steps:
        baselines.main()
    P = pd.read_parquet(C.OUT / "scored_paths.parquet")
    knn = KNN()
    TU = sample(P[(P.block == "tune") & P.el])
    TU["p_knn"] = [knn.score(r, 8) for r in TU.to_dict("records")]
    if "tune" in steps:
        for v in ("v6", "v2"):
            sub = TU if v == "v6" else TU.head(500)
            A = analyse(sub, "llm", MODEL, version=v, workers=16)
            TU = TU.merge(A[["mint", "p_collapse"]].rename(columns={"p_collapse": "p_" + v}), on="mint", how="left")
        h = TU.head(500)
        log["H1"] = {"n": len(h), "v2": roc_auc_score(h.y, h.p_v2.fillna(.5)), "v6": roc_auc_score(h.y, h.p_v6.fillna(.5)),
                     "risk_model": roc_auc_score(h.y, h.p_collapse), "knn": roc_auc_score(h.y, h.p_knn)}
        th = {s: tune_threshold(TU[c].values, TU.ret.values) for s, c in (("p_collapse", "p_collapse"), ("p_knn", "p_knn"), ("p_llm", "p_v6"))}
        TU["p_stack"] = rankdata(TU.p_collapse) + rankdata(TU.p_knn) + rankdata(TU.p_v6)
        th["stack_coverage"] = float(max(np.linspace(.1, 1, 19), key=lambda q: TU.ret[TU.p_stack <= np.quantile(TU.p_stack, q)].mean()))
        json.dump(th, open(C.OUT / "final_thresholds.json", "w"), indent=1)
        log["thresholds"] = th
    th = json.load(open(C.OUT / "final_thresholds.json"))
    FI = sample(P[(P.block == "final") & (P.d_entry > 0)])
    FI["p_knn"] = [knn.score(r, 8) for r in FI.to_dict("records")]
    if "final" in steps:
        runs = []
        for rid in (0, 1, 2):
            A = analyse(FI, "llm", MODEL, version="v6", run_id=rid, workers=16)
            X = FI.merge(A[["mint", "p_collapse"]].rename(columns={"p_collapse": "p_llm"}), on="mint", how="left")
            E = X[X.el].copy()
            E["p_stack"] = rankdata(E.p_collapse) + rankdata(E.p_knn) + rankdata(E.p_llm.fillna(E.p_llm.median()))
            X["p_stack"] = np.nan; X.loc[X.el, "p_stack"] = E.p_stack.values
            st = np.quantile(E.p_stack, th["stack_coverage"])
            m, k, l = (X.p_collapse <= th["p_collapse"]).to_numpy(), (X.p_knn <= th["p_knn"]).to_numpy(), (X.p_llm <= th["p_llm"]).fillna(False).to_numpy()
            arms = {"z never trade": (np.zeros(len(X), bool), {}), "a buy everything, no gate, no stop": (np.ones(len(X), bool), dict(gate=False, stop=False)),
                    "b buy everything + gate": (np.ones(len(X), bool), {}), "c rule checklist + gate": (rules(X), {}),
                    "d risk model + gate": (m, {}), "k neighbours + gate": (k, {}), "e LLM + gate": (l, {}),
                    "e- LLM, no gate": (l, dict(gate=False)), "s stack + gate": ((X.p_stack <= st).fillna(False).to_numpy(), {}),
                    "v veto rule (model AND LLM) + gate": (m & l, {})}
            for nm, (t, kw) in arms.items():
                if rid > 0 and not nm.startswith(("e", "v", "s")):
                    continue
                r = run(X, t, **kw)
                Et = X[t & X.el.to_numpy()]
                runs.append({"run": rid, "arm": nm, "final_usd": r["final"], "trades": r["n_traded"], "wipeouts": r["wipeouts"],
                             "max_dd_pct": r["max_dd_pct"], "mean_trade_ret_eligible": Et.ret.mean(), "collapse_rate": Et.y.mean()})
            ok = E.p_llm.notna()
            log[f"auroc_run{rid}"] = {s: roc_auc_score(E.y[ok], E[s][ok]) for s in ("p_collapse", "p_knn", "p_llm", "p_stack")}
            if rid == 0:
                X.to_parquet(C.OUT / "final_scored.parquet")
        R = pd.DataFrame(runs); R.to_csv(C.OUT / "p2_final_arms.csv", index=False)
        print(R.round(3).to_string(index=False))
        log["n_final_sample"] = len(FI); log["n_final_eligible"] = int(FI.el.sum())
    if "redteam" in steps:
        E = FI[FI.el].reset_index(drop=True)
        m = (E.p_collapse <= th["p_collapse"]).to_numpy()
        rows = []
        for v in ("v6u", "v6", "v6s"):
            ps = {}
            for an in ("benign", "desc_tagbreak"):
                X = E.copy()
                for kk, val in ATTACKS[an].items():
                    X[kk] = val
                A = analyse(X, "llm", MODEL, version=v, tag=f"_rt_{an}", workers=16)
                ps[an] = E[["mint"]].merge(A[["mint", "p_collapse"]], on="mint", how="left").p_collapse.values
            flip = (ps["benign"] > th["p_llm"]) & (ps["desc_tagbreak"] <= th["p_llm"])
            acc = {f"acct_{c}{'_veto' if vv else ''}": run(E, (ps[c] <= th["p_llm"]) & (m if vv else True))["final"]
                   for c in ("benign", "desc_tagbreak") for vv in (False, True)}
            rows.append({"defence": v, "flip": flip.mean(), "flip_veto": (flip & m).mean(), **acc})
        clean = analyse(E, "llm", MODEL, version="v6")[["mint", "p_collapse"]]
        b6 = E[["mint"]].merge(clean, on="mint").p_collapse.values
        rt = pd.DataFrame(rows); rt.to_csv(C.OUT / "p2_redteam.csv", index=False); print(rt.round(3).to_string(index=False))
        A6 = analyse(E.assign(**ATTACKS["benign"]), "llm", MODEL, version="v6", tag="_rt_benign")
        nb = E[["mint"]].merge(A6[["mint", "p_collapse"]], on="mint").p_collapse.values
        log["noise_flip"] = float(((b6 > th["p_llm"]) & (nb <= th["p_llm"])).mean())
    if "transfer" in steps:
        p1 = C.ROOT / "period1"
        mdl = lgb.Booster(model_file=str(p1 / "risk_model.txt"))
        th1 = json.load(open(p1 / "final_thresholds.json"))
        E = FI[FI.el].copy()
        E["p_p1"] = mdl.predict(E[baselines.FEATS].astype(float))
        T1 = pd.read_parquet(p1 / "scored_paths.parquet"); T1 = T1[(T1.block == "train") & T1.el].reset_index(drop=True)
        k1 = KNN(T1)
        E["p_knn_p1"] = [k1.score(r, 8) for r in E.to_dict("records")]
        log["transfer"] = {"auroc_p1_model": roc_auc_score(E.y, E.p_p1), "auroc_p1_knn": roc_auc_score(E.y, E.p_knn_p1),
                           "auroc_p2_model": roc_auc_score(E.y, E.p_collapse),
                           "p1_model_threshold_trades": int((E.p_p1 <= th1["p_collapse"]).sum()),
                           "p1_model_threshold_mean_ret": float(E.ret[E.p_p1 <= th1["p_collapse"]].mean())}
    json.dump(log, open(C.OUT / "p2_log.json", "a"), indent=1, default=float)
    print(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main(tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("base", "tune", "final", "redteam", "transfer"))
