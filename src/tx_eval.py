"""Transaction-level signals (Jito tips, co-signed bundles, priority fees, trading programs, creator-funded buyers) on the launch
replay. Features use only trades with t <= decision time; creator funding uses transfers before the buyer's first buy.
Train-block patterns, then models with/without these features scored once on final."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import duckdb, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from launch_eval import FEATS, PARAMS, load, summarise

from config import ROOT as R; L = R / "raw" / "launch"
TF = ["jito_buy_share", "tip_sol", "cosigned_buy_share", "prio_med", "n_programs", "top_program_share", "funded_buyers", "funded_supply_pct",
      "creator_paid_sol", "relay_share"]
cache = R / "period2" / "tx_features.parquet"


def build(tds=(10, 30, 60, 120)):
    con = duckdb.connect(); con.execute("SET preserve_insertion_order = false")
    con.execute(f"""CREATE TABLE et AS SELECT e.mint, e.t, e.w, e.is_buy, e.sol, e.tok, e.block_time, m.num_signers, m.priority_fee, m.tip_amount,
                       m.prog_hash, m.first_signer
                    FROM read_parquet('{L / 'early_sample.parquet'}') e
                    LEFT JOIN read_parquet('{L / 'txm_early.parquet'}') m ON e.slot = m.slot AND e.tx_index = m.tx_index""")
    print("joined; share of trades with tx metadata:", con.execute("SELECT avg((num_signers IS NOT NULL)::INT) FROM et").fetchone(), flush=True)
    con.execute(f"""CREATE TABLE fund AS SELECT x.to_wallet AS w, c.mint, sum(x.sol) sol, min(x.block_time) first_fund
        FROM read_parquet('{L / 'xfer_early.parquet'}') x JOIN read_parquet('{L / 'cmeta.parquet'}') c ON x.from_wallet = c.creator
        WHERE x.to_wallet <> c.creator GROUP BY 1, 2""")
    # creator -> wallet transfers in any transaction (not only this token's), before the wallet's buy of this token
    con.execute(f"""CREATE TABLE cfund AS SELECT x.to_wallet AS w, x.from_wallet AS creator, min(x.block_time) first_fund, sum(x.sol) sol
        FROM read_parquet('{L / 'xfer_early.parquet'}') x WHERE x.from_wallet IN (SELECT creator FROM read_parquet('{L / 'cmeta.parquet'}'))
        GROUP BY 1, 2""")
    parts = []
    for td in tds:
        parts.append(con.execute(f"""
          WITH x AS (SELECT et.*, c.creator, c.supply FROM et JOIN read_parquet('{L / 'cmeta.parquet'}') c USING (mint) WHERE et.t <= {td}),
          b AS (SELECT * FROM x WHERE is_buy),
          pg AS (SELECT mint, prog_hash, count(*) n FROM b WHERE prog_hash IS NOT NULL GROUP BY 1, 2),
          pgs AS (SELECT mint, count(*) n_programs, max(n) / sum(n) top_program_share FROM pg GROUP BY 1),
          fb AS (SELECT b.mint, b.w, sum(b.tok) tok, any_value(b.supply) supply FROM b JOIN cfund f ON f.w = b.w AND f.creator = b.creator AND f.first_fund <= b.block_time
                 WHERE b.w <> b.creator GROUP BY 1, 2),
          fbs AS (SELECT mint, count(*) funded_buyers, 100 * sum(tok) / any_value(supply) funded_supply_pct FROM fb GROUP BY 1),
          cp AS (SELECT c.mint, sum(f.sol) creator_paid_sol FROM read_parquet('{L / 'cmeta.parquet'}') c JOIN cfund f ON f.creator = c.creator
                 AND f.first_fund <= c.ctime + INTERVAL {td} SECOND GROUP BY 1)
          SELECT b.mint, {td} AS t_dec, avg((tip_amount > 0)::INT) jito_buy_share, sum(coalesce(tip_amount, 0)) / 1e9 tip_sol,
                 avg((num_signers >= 2)::INT) cosigned_buy_share, median(priority_fee) / 1e9 prio_med,
                 avg((first_signer IS NOT NULL AND first_signer <> w)::INT) relay_share,
                 any_value(pgs.n_programs) n_programs, any_value(pgs.top_program_share) top_program_share,
                 coalesce(any_value(fbs.funded_buyers), 0) funded_buyers, coalesce(any_value(fbs.funded_supply_pct), 0) funded_supply_pct,
                 coalesce(any_value(cp.creator_paid_sol), 0) creator_paid_sol
          FROM b LEFT JOIN pgs USING (mint) LEFT JOIN fbs USING (mint) LEFT JOIN cp USING (mint) GROUP BY b.mint""").df())
        print("t_dec", td, len(parts[-1]), flush=True)
    T = pd.concat(parts); T.to_parquet(cache); return T


if __name__ == "__main__":
    T = pd.read_parquet(cache) if cache.exists() else build()
    P = load().merge(T, on=["mint", "t_dec"], how="inner")
    for c in TF:
        P[c] = P[c].astype(float)
    td, h = 30, 300
    tr = P[(P.block == "train") & (P.t_dec == td)].dropna(subset=[f"ret_{h}"]); cut = tr[f"ret_{h}"].quantile(.99)
    print(f"\nTRAIN entry {td}s hold {h}s: trimmed mean / win rate / 15-min graduation by quintile of each tx signal")
    for c in TF:
        x = tr[c]
        if x.nunique() < 3:
            print(c, "few distinct values; share > 0:", round((x > 0).mean(), 3)); continue
        q = pd.qcut(x.rank(method="first"), 5, labels=False); g = tr.groupby(q)
        print(f"{c:20s}", " | ".join(f"q{k}: x<={tr[c][q == k].max():.3g} trim {r[r <= cut].mean():+.3f} win {(r > 0).mean():.3f} grad {tr.grad_by_900[q == k].mean():.3f}"
                                     for k, r in g[f"ret_{h}"]))
    rows = []
    for td in (10, 30, 60, 120):
        for h in (300, 900):
            X = P[P.t_dec == td].dropna(subset=[f"ret_{h}"]); tr_, tu, fi = (X[X.block == b] for b in ("train", "tune", "final"))
            cf, ct = fi[f"ret_{h}"].quantile(.99), tu[f"ret_{h}"].quantile(.99)
            rows.append(summarise("buy every token", td, h, fi, fi, cf))
            rows.append(summarise("no insiders: no creator-funded buyers, no co-signed buys", td, h,
                                  fi[(fi.funded_buyers == 0) & (fi.cosigned_buy_share == 0)], fi, cf))
            for nm, feats in (("model, market features", FEATS), ("model, + transaction features", FEATS + TF)):
                m = lgb.train(PARAMS, lgb.Dataset(tr_[feats].astype(float), (tr_[f"ret_{h}"] > 0).astype(int)), 400)
                ptu, pfi = m.predict(tu[feats].astype(float)), m.predict(fi[feats].astype(float))
                best = max((.005, .01, .02, .05, .1, .2), key=lambda q: (lambda s: s[s <= ct].mean())(tu[f"ret_{h}"][ptu >= np.quantile(ptu, 1 - q)]))
                d = summarise(f"{nm}, top {best:.1%}", td, h, fi[pfi >= np.quantile(ptu, 1 - best)], fi, cf)
                d["auroc_final"] = roc_auc_score(fi[f"ret_{h}"] > 0, pfi); rows.append(d)
    S = pd.DataFrame(rows); S.to_csv(R / "period2" / "tx_strategies.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(S[["strategy", "t_dec", "hold", "n", "mean", "mean_lo", "mean_hi", "trim", "trim_lo", "trim_hi", "median", "win", "auroc_final"]].round(3).to_string(index=False))
    print("any mean CI > 0:", int((S.mean_lo > 0).sum()), " any trimmed CI > 0:", int((S.trim_lo > 0).sum()))
