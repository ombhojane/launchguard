"""Evaluate launch-phase signals and strategies (period 2 sample).
1. patterns: decile tables of single signals on the TRAIN block only (exploration; nothing here touches tune/final)
2. strategies: for each (entry time, hold), models trained on train, cutoff chosen on tune (trimmed mean), scored once on
   final: n, mean, trimmed mean (trades above the final block's 99th-percentile return dropped), median, win rate,
   day-clustered 95% intervals, and a same-count random pick for comparison. Plus practitioner-style rule checklists.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score

from config import ROOT as R
H = (60, 300, 900, 1800)
FEATS = ["n_tr", "n_buy", "u_buy", "u_sell", "sol_buy", "sol_sell", "rsr_now", "px_mult", "dd_from_max", "max_trade", "n_tr_30s", "net_30s",
         "t_to_5", "t_to_15", "t_to_30", "frontend_buy_share", "snipe13_n", "n_wash_wallets", "trades_per_sol",
         "dev_buy_sol", "dev_sold_frac", "dev_hold_pct", "bundle_n", "bundle_sol", "snipe_n", "snipe_pct", "snipe_sold_frac",
         "holders", "top10_pct", "fresh_share", "n_smart", "smart_sol_share", "n_botsnipers", "n_losers", "buyer_pnl_ratio", "buyer_exp_med",
         "cr_past", "cr_past_grad", "cr_24h", "mkt_creates_1h", "mkt_grads_1h", "copy_sym", "copy_name", "copy_sym_1h", "mayhem"]
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)


def load():
    P = pd.read_parquet(R / "period2" / "launch_panel.parquet")
    P["day"] = pd.to_datetime(P.ctime).dt.floor("D")
    return P


def patterns(P, td=60, h=300, out=None):
    tr = P[(P.block == "train") & (P.t_dec == td)].dropna(subset=[f"ret_{h}"])
    r = tr[f"ret_{h}"]; cut = r.quantile(.99); rows = []
    for f in FEATS:
        x = tr[f]
        if x.nunique() < 3:
            continue
        q = pd.qcut(x.rank(method="first"), 10, labels=False)
        for d, g in tr.groupby(q):
            rr = g[f"ret_{h}"]
            rows.append(dict(feat=f, decile=int(d), x_lo=g[f].min(), x_hi=g[f].max(), n=len(g), med=rr.median(), trim=rr[rr <= cut].mean(),
                             win=(rr > 0).mean(), p2x=(rr > 1).mean(), grad=g[f"grad_by_{h}"].mean()))
    T = pd.DataFrame(rows)
    # spread = best minus worst decile of the trimmed mean, a crude strength measure
    S = T.groupby("feat").agg(spread_trim=("trim", lambda v: v.max() - v.min()), best_trim=("trim", "max"), best_win=("win", "max"),
                              top_dec_trim=("trim", "last"), bot_dec_trim=("trim", "first")).sort_values("spread_trim", ascending=False)
    if out is not None:
        T.to_csv(out / f"launch_patterns_td{td}_h{h}.csv", index=False); S.to_csv(out / f"launch_pattern_strength_td{td}_h{h}.csv")
    return T, S


def dayboot(r, days, B=1000, seed=0):
    rng = np.random.default_rng(seed); ud = np.unique(days); idx = {d: np.where(days == d)[0] for d in ud}; m = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        m.append(np.nanmean(r[ii]) if len(ii) else np.nan)
    return np.nanpercentile(m, [2.5, 97.5])


def summarise(name, td, h, pick, fi, cut):
    r = pick[f"ret_{h}"].to_numpy(); d = pick.day.to_numpy()
    if len(r) < 10:
        return dict(strategy=name, t_dec=td, hold=h, n=len(r))
    lo, hi = dayboot(r, d); rt = np.where(r <= cut, r, np.nan); tlo, thi = dayboot(np.nan_to_num(rt, nan=np.nan), d)
    allr = fi[f"ret_{h}"].to_numpy(); rng = np.random.default_rng(1)
    rand = [rng.choice(allr, len(r), replace=False).mean() for _ in range(300)]
    return dict(strategy=name, t_dec=td, hold=h, n=len(r), mean=r.mean(), mean_lo=lo, mean_hi=hi, trim=np.nanmean(rt), trim_lo=tlo, trim_hi=thi,
                median=np.median(r), win=(r > 0).mean(), p2x=(r > 1).mean(), sol_pnl=0.25 * r.sum(),
                p_random_mean_better=np.mean(np.array(rand) >= r.mean()))


def strategies(P, tds=(10, 30, 60, 120, 300, 600), holds=H):
    rows = []
    for td in tds:
        for h in holds:
            X = P[P.t_dec == td].dropna(subset=[f"ret_{h}"]).copy()
            tr, tu, fi = (X[X.block == b] for b in ("train", "tune", "final"))
            y = lambda D, k: (D[f"ret_{h}"] > k).astype(int)
            cut_tu, cut_fi = tu[f"ret_{h}"].quantile(.99), fi[f"ret_{h}"].quantile(.99)
            rows.append(summarise("buy every token", td, h, fi, fi, cut_fi))
            for tgt, k in (("P(profit)", 0.0), ("P(2x)", 1.0)):
                m = lgb.train(PARAMS, lgb.Dataset(tr[FEATS].astype(float), y(tr, k)), 400)
                ptu, pfi = m.predict(tu[FEATS].astype(float)), m.predict(fi[FEATS].astype(float))
                best = max((.005, .01, .02, .05, .1, .2), key=lambda q: (lambda s: s[s <= cut_tu].mean())(tu[f"ret_{h}"][ptu >= np.quantile(ptu, 1 - q)]))
                pick = fi[pfi >= np.quantile(ptu, 1 - best)]
                d = summarise(f"model {tgt}, top {best:.1%} on tune", td, h, pick, fi, cut_fi)
                d["auroc_final"] = roc_auc_score(y(fi, k), pfi) if y(fi, k).nunique() > 1 else np.nan
                rows.append(d)
            chk = fi[(fi.dev_sold_frac == 0) & (fi.bundle_n == 0) & (fi.top10_pct < 30) & (fi.copy_sym == 0) & (fi.snipe_pct < 10)]
            rows.append(summarise("checklist: dev holding, no bundle, top10<30%, original, snipers<10%", td, h, chk, fi, cut_fi))
            sm = fi[fi.n_smart >= 2]
            rows.append(summarise("smart money: 2+ historically profitable buyers", td, h, sm, fi, cut_fi))
            print(td, h, flush=True)
    S = pd.DataFrame(rows); S.to_csv(R / "period2" / "launch_strategies.csv", index=False); return S


if __name__ == "__main__":
    P = load()
    for td, h in ((30, 300), (60, 900), (120, 900)):
        T, S = patterns(P, td, h, R / "period2")
        print(f"== strongest single signals, train block, entry {td}s, hold {h}s"); print(S.head(15).round(3).to_string())
    S = strategies(P)
    pd.set_option("display.width", 250)
    print(S[["strategy", "t_dec", "hold", "n", "mean", "mean_lo", "mean_hi", "trim", "trim_lo", "trim_hi", "median", "win", "p2x", "auroc_final"]].round(3).to_string(index=False))
