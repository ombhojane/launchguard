"""Part-by-part comparison on the period-1 test block. Everything is frozen before this runs (see docs/freeze_period1.md):
risk model (train), neighbours memory (train), prompt v6 on gpt-5.4-nano, and each scorer's skip threshold
chosen on the tune block by the same rule (max mean per-trade return, at least 10% coverage)."""
import hashlib, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import config as C
from analyst import analyse
from memory import KNN
from sim import run
from baselines import rules, stats, MIN_COVERAGE

MODEL, VERSION = "gpt-5.4-nano", "v6"


def tune_threshold(score, ret):
    qs = np.linspace(MIN_COVERAGE, 1.0, 19)
    cand = [np.quantile(score, q) for q in qs]
    return float(max(cand, key=lambda t: ret[score <= t].mean()))


def main():
    P = pd.read_parquet(C.OUT / "scored_paths.parquet")
    knn = KNN()
    TU = P[(P.block == "tune") & P.el].reset_index(drop=True)
    FI = P[(P.block == "final") & (P.d_entry > 0)].sort_values("ts_dec").reset_index(drop=True)   # every final token with a pool
    for X in (TU, FI):
        X["p_knn"] = [knn.score(r, 8) for r in X.to_dict("records")]
    # tune-block LLM scores: already computed for dev and check splits (run 0)
    A_tu = analyse(TU, "llm", MODEL, version=VERSION)
    TU = TU.merge(A_tu[["mint", "p_collapse"]].rename(columns={"p_collapse": "p_llm"}), on="mint")
    # rank-average stack: ranks are taken within each block, the combination rule is fixed (equal weights)
    for X in (TU,):
        X["p_stack"] = rankdata(X.p_collapse) + rankdata(X.p_knn) + rankdata(X.p_llm)
    th = {s: tune_threshold(TU[s].values, TU.ret.values) for s in ("p_collapse", "p_knn", "p_llm")}
    # the stack's threshold is a coverage share, because its scale is block-relative
    cov_stack = max(np.linspace(MIN_COVERAGE, 1, 19), key=lambda q: TU.ret[TU.p_stack <= np.quantile(TU.p_stack, q)].mean())
    th["stack_coverage"] = float(cov_stack)
    json.dump(th, open(C.OUT / "final_thresholds.json", "w"), indent=1)
    print("frozen thresholds (from tune):", {k: round(v, 3) for k, v in th.items()})

    A = analyse(FI, "llm", MODEL, version=VERSION, run_id=0, workers=16)
    FI = FI.merge(A[["mint", "p_collapse", "thesis", "red_flags", "in_tok", "out_tok"]].rename(columns={"p_collapse": "p_llm"}), on="mint")
    usd = (FI.in_tok.sum() * .2 + FI.out_tok.sum() * 1.25) / 1e6
    E = FI[FI.el].copy()
    # stack on the final block: ranks within the eligible final tokens (no outcome information used)
    E["p_stack"] = rankdata(E.p_collapse) + rankdata(E.p_knn) + rankdata(E.p_llm.fillna(E.p_llm.median()))
    stack_th = np.quantile(E.p_stack, th["stack_coverage"])
    print(f"final: {len(FI)} tokens with a pool, {len(E)} pass the gate, LLM cost {usd:.2f} USD, invalid {int(FI.p_llm.isna().sum())}")
    rng = np.random.default_rng(0)
    auc = {}
    for s in ("p_collapse", "p_knn", "p_llm", "p_stack"):
        ok = E[s].notna()
        auc[s] = roc_auc_score(E.y[ok], E[s][ok])
    print("final AUROC (gate-eligible):", {k: round(v, 3) for k, v in auc.items()})
    sel = {"d  risk model + gate": E.p_collapse <= th["p_collapse"], "k  8 similar launches + gate": E.p_knn <= th["p_knn"],
           "e  LLM analyst (v6) + gate": E.p_llm <= th["p_llm"], "s  model + neighbours + LLM + gate": E.p_stack <= stack_th,
           "c  rule checklist + gate": pd.Series(rules(E), index=E.index), "b  buy everything that passes the gate": pd.Series(True, index=E.index)}
    U = []
    for nm, m in sel.items():
        m = m.fillna(False).to_numpy()
        row = stats(E.ret[m], rng, nm, block="final")
        draws = [E.ret.sample(int(m.sum()), random_state=i).mean() for i in range(2000)]
        row["random_same_count_mean"] = float(np.mean(draws)); row["p_beats_random"] = float((E.ret[m].mean() > np.array(draws)).mean())
        row["collapse_rate"] = float(E.y[m].mean()); U.append(row)
    U = pd.DataFrame(U).drop(columns=["loss_per_100_tokens_usd"], errors="ignore")
    # account view: FI rows (with pool), gate on/off
    FI["p_stack"] = np.nan
    FI.loc[FI.el, "p_stack"] = E.p_stack.values
    take = {"z  never trade": np.zeros(len(FI), bool), "a  buy everything, no gate, no stop": np.ones(len(FI), bool),
            "b  buy everything + gate": np.ones(len(FI), bool), "c  rule checklist + gate": rules(FI),
            "d  risk model + gate": (FI.p_collapse <= th["p_collapse"]).to_numpy(),
            "k  8 similar launches + gate": (FI.p_knn <= th["p_knn"]).to_numpy(),
            "e  LLM analyst + gate": (FI.p_llm <= th["p_llm"]).fillna(False).to_numpy(),
            "e- LLM analyst, no gate": (FI.p_llm <= th["p_llm"]).fillna(False).to_numpy(),
            "s  model + neighbours + LLM + gate": (FI.p_stack <= stack_th).fillna(False).to_numpy()}
    acct = []
    for nm, t in take.items():
        kw = dict(gate=not (nm.startswith("a ") or "no gate" in nm), stop=not nm.startswith("a "))
        r = run(FI, t, **kw)
        acct.append({"strategy": nm, **{c: r[c] for c in ["final", "ret_pct", "n_wanted", "n_traded", "win_rate", "max_dd_pct", "wipeouts"]}})
    Acc = pd.DataFrame(acct)
    U.to_csv(C.OUT / "final_per_trade.csv", index=False); Acc.to_csv(C.OUT / "final_account.csv", index=False)
    FI.to_parquet(C.OUT / "final_scored.parquet")
    pd.set_option("display.width", 250)
    print(U.round(3).to_string(index=False)); print(Acc.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
