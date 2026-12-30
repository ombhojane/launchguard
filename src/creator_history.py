"""Do creators with past successes, or a large first buy by the creator, make a launch worth buying?
Uses the short-hold replay (5 s hold and longer) and the number of tokens the creator had graduated before this launch."""
import pandas as pd
from config import ROOT as R
from launch_eval import dayboot

S = pd.read_parquet(R / "period2" / "short_hold.parquet"); S = S[S.entry.str.startswith(("A", "B", "E"))]
GROUPS = {"all tokens": lambda X: X.mint.notna(), "creator graduated 1+ tokens before": lambda X: X.cr_grad_before >= 1,
          "creator never graduated a token": lambda X: X.cr_grad_before == 0, "creator's first buy >= 0.5 SOL": lambda X: X.dev_buy_sol >= .5}
rows = []
for (entry, block), X in S.groupby(["entry", "block"]):
    for name, f in GROUPS.items():
        Y = X[f(X)]
        for col in ("r5", "r30", "r90"):
            r = Y[col].to_numpy(); lo, hi = dayboot(r, Y.day.to_numpy(), B=300)
            rows.append(dict(entry=entry[:2], block=block, group=name, hold=col, n=len(r), mean=r.mean(), lo=lo, hi=hi, win=(r > 0).mean()))
T = pd.DataFrame(rows); T.to_csv(R / "period2" / "creator_history.csv", index=False)
pd.set_option("display.width", 200); print(T[T.block == "final"].round(3).to_string(index=False))
