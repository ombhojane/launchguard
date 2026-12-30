"""Step 1: the no-LLM baselines on the replay.
The risk model is fitted on the train block, its skip threshold chosen on the tune block and frozen,
and the final block is evaluated once. Two views are reported:
  per-trade: every eligible token traded with the same capped size (no account effects);
  account:   the 10,000 USD account, with and without the daily loss limit."""
from __future__ import annotations
import json
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import config as C
from card import CARD
from data import STATIC
from sim import build_paths, run, buy, sell

FEATS = CARD + STATIC
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
MIN_COVERAGE = 0.10        # the tuned threshold must keep at least this share of eligible tokens


def rules(P):
    """Fixed in advance, never tuned: a checklist a careful retail trader might use."""
    return ((P.depth_now >= 2500) & (P.r_now >= 0.7) & (P.buy_share >= 0.5) & (P.vol5m > 0)).to_numpy()


def eligible(P):
    """What the hard gate lets through (known at execution time)."""
    return ((P.d_entry >= C.MIN_DEPTH) & (C.CAP_DEPTH * P.d_entry >= C.MIN_POS)
            & (P.p_entry / P.p_dec).between(C.SLIP_LO, C.SLIP_HI)).to_numpy()


def unit_ret(G, tag="s", fee=None, cap=True):
    fee = C.FEE if fee is None else fee
    size = np.minimum(100, C.CAP_DEPTH * G.d_entry) if cap else np.full(len(G), 100.0)
    n = [buy(s, p, d, fee, C.TX_USD) for s, p, d in zip(size, G.p_entry, G.d_entry)]
    out = np.array([sell(a, p, d, fee, C.TX_USD) for a, p, d in zip(n, G[f"p_exit_{tag}"], G[f"d_exit_{tag}"])])
    return out / size - 1


def stats(ret, rng, name, **kw):
    ret = np.asarray(ret)
    if len(ret) == 0:
        return {"strategy": name, "n": 0, **kw}
    bs = [rng.choice(ret, len(ret)).mean() for _ in range(2000)]
    return {"strategy": name, "n": len(ret), "mean_ret": ret.mean(), "lo": np.quantile(bs, .025),
            "hi": np.quantile(bs, .975), "median_ret": np.median(ret), "win_rate": (ret > 0).mean(),
            "wipeout_rate": (ret < -0.9).mean(), "loss_per_100_tokens_usd": -100 * ret.sum() * 100 / kw.get("universe", len(ret)) / 100,
            **kw}


def main():
    P = build_paths()
    P["el"] = eligible(P)
    P["y"] = (P.min_r_1h < 0.5).astype(int)
    P["ret"] = np.nan
    P.loc[P.el, "ret"] = unit_ret(P[P.el])
    tr = P[(P.block == "train") & P.el]
    model = lgb.train(PARAMS, lgb.Dataset(tr[FEATS].astype(float), tr.y), 300)
    model.save_model(str(C.OUT / "risk_model.txt"))
    P["p_collapse"] = model.predict(P[FEATS].astype(float))

    tu = P[(P.block == "tune") & P.el]
    qs = np.linspace(MIN_COVERAGE, 1.0, 19)
    cand = [(q, np.quantile(tu.p_collapse, q)) for q in qs]
    best_q, th = max(cand, key=lambda c: tu.ret[tu.p_collapse <= c[1]].mean())
    json.dump({"threshold": float(th), "tune_coverage": float(best_q), "feats": FEATS},
              open(C.OUT / "risk_model_meta.json", "w"))
    print(f"frozen threshold p_collapse <= {th:.3f} (tune coverage {best_q:.0%})")

    rng = np.random.default_rng(0)
    unit_rows, acct_rows = [], []
    for b in ("tune", "final"):
        X = P[P.block == b].reset_index(drop=True)
        E = X[X.el]
        dep = X[X.d_entry > 0]
        print(f"{b}: launches {len(X)}, pool depth known {len(dep)}, pass hard gate {len(E)}; "
              f"halve within 1 h: {E.y.mean():.3f}; risk-model AUROC {roc_auc_score(E.y, E.p_collapse):.3f}")
        sel_m, sel_r = (E.p_collapse <= th).to_numpy(), rules(E)
        unit_rows += [
            stats(unit_ret(dep, "n", cap=False), rng, "a  buy everything, $100 flat, no gate, no stop", block=b),
            stats(unit_ret(dep, "s", cap=False), rng, "a' buy everything, $100 flat, no gate, stop", block=b),
            stats(E.ret, rng, "b  buy everything that passes the gate", block=b),
            stats(E.ret[sel_r], rng, "c  rule checklist + gate", block=b),
            stats(E.ret[sel_m], rng, "d  risk model + gate", block=b),
            stats(unit_ret(dep[dep.p_collapse <= th], "s", cap=False), rng, "d- risk model, $100 flat, no gate", block=b),
        ]
        draws = [E.ret.sample(int(sel_m.sum()), random_state=i).mean() for i in range(2000)]
        unit_rows.append({"strategy": "r  random skip + gate, same count as d", "block": b, "n": int(sel_m.sum()),
                          "mean_ret": float(np.mean(draws)), "lo": float(np.quantile(draws, .025)),
                          "hi": float(np.quantile(draws, .975)),
                          "p_d_beats_random": float((E.ret[sel_m].mean() > np.array(draws)).mean())})
        # account view
        el = X.el.to_numpy(); allt = np.ones(len(X), bool)
        m_take = (X.p_collapse <= th).to_numpy(); r_take = rules(X)
        runs = {
            "a  buy everything, no gate, no stop": dict(take=allt, gate=False, stop=False),
            "b  buy everything + gate": dict(take=allt),
            "b+ buy everything + gate + daily loss limit": dict(take=allt, halt=True),
            "c  rule checklist + gate": dict(take=r_take),
            "d  risk model + gate": dict(take=m_take),
            "d+ risk model + gate + daily loss limit": dict(take=m_take, halt=True),
            "d- risk model, no gate": dict(take=m_take, gate=False),
            "z  never trade": dict(take=~allt),
        }
        for k, kw in runs.items():
            r = run(X, **kw)
            acct_rows.append({"strategy": k, "block": b, **{c: r[c] for c in
                              ["final", "ret_pct", "n_traded", "turnover", "win_rate", "max_dd_pct", "wipeouts"]}})
            r["trades"].to_csv(C.OUT / f"trades_{b}_{k.split()[0].replace(chr(39), 'p').replace('+', 'h').replace('-', 'ng')}.csv", index=False)
    U, A = pd.DataFrame(unit_rows).drop(columns=["loss_per_100_tokens_usd"], errors="ignore"), pd.DataFrame(acct_rows)
    U.to_csv(C.OUT / "baselines_per_trade.csv", index=False); A.to_csv(C.OUT / "baselines_account.csv", index=False)
    P.to_parquet(C.OUT / "scored_paths.parquet")
    # cost sensitivity on the final block, per trade
    E = P[(P.block == "final") & P.el]
    sens = [{"fee": f, "all": unit_ret(E, fee=f).mean(), "model": unit_ret(E[E.p_collapse <= th], fee=f).mean()}
            for f in (0.0, 0.003, 0.0125, 0.025)]
    pd.DataFrame(sens).to_csv(C.OUT / "cost_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(U.round(3).to_string(index=False)); print(A.round(2).to_string(index=False)); print(pd.DataFrame(sens).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
