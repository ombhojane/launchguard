"""Social / news signals on the launch replay: train-block patterns, then strategies scored once on final."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from launch_eval import FEATS, PARAMS, load, summarise

from config import ROOT as R
SF = ["has_twitter", "tw_is_status", "has_telegram", "has_website", "web_is_news", "web_is_x", "desc_len", "desc_has_url",
      "tweet_age_s", "same_tweet_before", "same_handle_before", "first_on_tweet", "handle_pop_train"]
M = pd.read_parquet(R / "period2" / "meta_features.parquet")
P = load().merge(M, on="mint", how="inner")
# author popularity measured on the train block only (number of launches referencing the handle)
pop = P[(P.block == "train") & (P.t_dec == 30)].tw_author.value_counts()
P["handle_pop_train"] = P.tw_author.map(pop).where(P.tw_author >= 0, 0).fillna(0)
print("tokens with metadata in the panel:", P[P.t_dec == 30].mint.nunique(), " by block:", P[P.t_dec == 30].block.value_counts().to_dict())
td, h = 30, 300
tr = P[(P.block == "train") & (P.t_dec == td)].dropna(subset=[f"ret_{h}"]); cut = tr[f"ret_{h}"].quantile(.99)
def tab(name, grp):
    g = tr.groupby(grp)[f"ret_{h}"]
    t = pd.DataFrame({"n": g.size(), "median": g.median(), "win": g.apply(lambda r: (r > 0).mean()), "trim": g.apply(lambda r: r[r <= cut].mean()),
                      "grad15": tr.groupby(grp)[f"grad_by_900"].mean()})
    print(f"\nTRAIN entry {td}s hold {h}s by {name}"); print(t.round(3).to_string())
tab("tweet link", tr.tw_is_status)
tab("tweet age at launch", pd.cut(tr.tweet_age_s / 60, [-1e9, 0, 1, 5, 30, 1440, 1e12], labels=["<0", "0-1m", "1-5m", "5-30m", "30m-1d", ">1d"]))
tab("first launch on that tweet", tr.first_on_tweet.where(tr.tw_is_status == 1))
tab("author popularity (train launches)", pd.cut(tr.handle_pop_train, [-1, 0, 2, 10, 50, 1e9], labels=["0", "1-2", "3-10", "11-50", ">50"]))
tab("news-site link", tr.web_is_news); tab("telegram", tr.has_telegram)
rows = []
for td in (10, 30, 60, 120):
    for h in (300, 900):
        X = P[P.t_dec == td].dropna(subset=[f"ret_{h}"]); tr_, tu, fi = (X[X.block == b] for b in ("train", "tune", "final"))
        cf = fi[f"ret_{h}"].quantile(.99); ct = tu[f"ret_{h}"].quantile(.99)
        rows.append(summarise("buy every token (with metadata)", td, h, fi, fi, cf))
        rule = (fi.first_on_tweet == 1) & (fi.tweet_age_s.between(0, 300)) & (fi.handle_pop_train >= 10)
        rows.append(summarise("news race: first launch on a <5-min-old tweet by a popular author", td, h, fi[rule], fi, cf))
        for nm, feats in (("model, market features", FEATS), ("model, + social features", FEATS + SF)):
            m = lgb.train(PARAMS, lgb.Dataset(tr_[feats].astype(float), (tr_[f"ret_{h}"] > 0).astype(int)), 400)
            ptu, pfi = m.predict(tu[feats].astype(float)), m.predict(fi[feats].astype(float))
            best = max((.005, .01, .02, .05, .1, .2), key=lambda q: (lambda s: s[s <= ct].mean())(tu[f"ret_{h}"][ptu >= np.quantile(ptu, 1 - q)]))
            d = summarise(f"{nm}, top {best:.1%}", td, h, fi[pfi >= np.quantile(ptu, 1 - best)], fi, cf)
            d["auroc_final"] = roc_auc_score(fi[f"ret_{h}"] > 0, pfi); rows.append(d)
S = pd.DataFrame(rows); S.to_csv(R / "period2" / "social_strategies.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(S[["strategy", "t_dec", "hold", "n", "mean", "mean_lo", "mean_hi", "trim", "trim_lo", "trim_hi", "median", "win", "auroc_final"]].round(3).to_string(index=False))
print("any mean CI > 0:", int((S.mean_lo > 0).sum()), " any trimmed CI > 0:", int((S.trim_lo > 0).sum()))
