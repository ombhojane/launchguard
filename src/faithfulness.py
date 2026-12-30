"""Are the analyst's red flags true of the card it saw? Keyword rules checked against card fields (final block, v6, run 0)."""
import re, numpy as np, pandas as pd
import config as C

FI = pd.read_parquet(C.OUT / "final_scored.parquet")
RULES = {   # flag pattern -> (claim, check that the claim is TRUE on the card)
    "creator rug history": (r"\brug", lambda r: r.creator_past_rugs > 0),
    "pool depth falling": (r"(liquidity|depth).{0,40}(declin|drop|fall|shrink|drain|collaps|pull|thin|reduc|weak)|(declin|drop|fall|shrink|drain|collaps|reduc).{0,30}(liquidity|depth)",
                           lambda r: r.depth_ratio < 1),
    "big run-up / pump": (r"(run-?up|pump|surge|spike|parabolic|x\d+(\.\d+)?\s*(gain|move|up)|rapid(ly)? (rise|climb))", lambda r: r.r_max >= 1.3),
    "already crashed": (r"(already (crash|dump|collaps|fell|down)|post-collapse|crashed)", lambda r: r.r_now <= 0.7 or r.r_min <= 0.5),
    "sells outweigh buys": (r"sell(s|ing)? (pressure|exceed|outnumber|dominat|outweigh)|more sells", lambda r: r.sells5m > r.buys5m),
    "holder concentration": (r"(concentrat|top ?10|top-?heavy|whale)", lambda r: (r.initial_top10_pct_corrected or 0) >= 20),
    "low or thin liquidity": (r"(thin|low|shallow|small) (liquidity|pool|depth)", lambda r: r.depth_now < 5000),
}
rows, per = [], []
for r in FI[FI.red_flags.notna()].itertuples():
    flags = list(r.red_flags) if r.red_flags is not None else []
    for f in flags:
        fl = f.lower()
        hit = [name for name, (pat, _) in RULES.items() if re.search(pat, fl)]
        for name in hit:
            per.append({"rule": name, "true": bool(RULES[name][1](r)), "flag": f})
        rows.append({"matched": bool(hit)})
D = pd.DataFrame(per)
S = D.groupby("rule").agg(n=("true", "size"), true_share=("true", "mean")).sort_values("n", ascending=False)
print(f"{len(rows)} red flags on {FI.red_flags.notna().sum()} tokens; {np.mean([x['matched'] for x in rows]):.0%} match a checkable rule")
print(S.round(3).to_string())
print(f"overall: {D.true.mean():.1%} of checkable flags are true of the card")
for name in S.index[:4]:
    bad = D[(D.rule == name) & ~D.true].flag.head(2).tolist()
    if bad: print(" false examples,", name, ":", bad)
S.to_csv(C.OUT / "faithfulness.csv")
