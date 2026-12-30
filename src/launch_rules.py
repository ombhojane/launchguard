"""Trader rules of thumb on the launch replay: 6 fixed rules x 4 entry times x 2 holding times, scored on the test block."""
import pandas as pd
from config import ROOT as R
from launch_eval import load, summarise

RULES = {
    "buy the dip after insiders leave: snipers and creator fully out, price <= 50% of its high, 5+ trades in the last 30 s":
        lambda X: (X.snipe_sold_frac >= .99) & (X.dev_sold_frac >= .99) & (X.dd_from_max >= 2) & (X.n_tr_30s >= 5),
    "organic demand: 50%+ app buys, 20+ buyers, no bundle":
        lambda X: (X.frontend_buy_share >= .5) & (X.u_buy >= 20) & (X.bundle_n == 0),
    "fast fill: 30 SOL raised within 60 s": lambda X: X.t_to_30.notna() & (X.t_to_30 <= 60),
    "fast fill + organic + original name":
        lambda X: X.t_to_30.notna() & (X.t_to_30 <= 60) & (X.frontend_buy_share >= .5) & (X.copy_sym == 0),
    "momentum: price 2x+ and net buying in the last 30 s": lambda X: (X.px_mult >= 2) & (X.net_30s > 0),
    "near graduation: 60+ SOL raised": lambda X: X.rsr_now >= 60,
}

if __name__ == "__main__":
    P = load(); rows = []
    for td in (30, 60, 120, 300):
        for h in (300, 900):
            X = P[(P.t_dec == td) & (P.block == "final")].dropna(subset=[f"ret_{h}"]); cut = X[f"ret_{h}"].quantile(.99)
            rows += [summarise(nm, td, h, X[f(X)], X, cut) for nm, f in RULES.items()]
    T = pd.DataFrame(rows); T.to_csv(R / "period2" / "launch_rules.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
    print(T[["strategy", "t_dec", "hold", "n", "mean", "mean_lo", "mean_hi", "trim", "trim_lo", "trim_hi"]].round(3).to_string(index=False))
    print("cells:", len(T), " mean CI > 0:", int((T.mean_lo > 0).sum()), " trimmed CI > 0:", int((T.trim_lo > 0).sum()))
