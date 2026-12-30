"""Paper figures. Fig 1: tail-free account over time, period-2 final block, LLM run 0. Fig 2: short-hold return by entry block."""
import json, sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("DATASET", "p2")
os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
from sim import run
import agent_full_lib as A

OUT = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})

# ---- Figure 1
X, m, l, nt = A.final_sample(0)
arms = [("Risk model only", m, BLUE), ("+ circuit breaker", A.breaker(X, m), ORANGE), ("LaunchGuard", A.breaker(X, m & l), AQUA)]
fig, ax = plt.subplots(figsize=(2.15, 2.1))
t0, t1 = X.ts_entry.min(), X.ts_exit_s.max()
ax.plot([t0, t1], [10000, 10000], color=GREY, lw=1, ls=(0, (4, 3)))
ax.text(t1, 10000, "  Never trade  $10,000", va="center", ha="left", color=INK, fontsize=6.5)
for name, take, col in arms:
    T = run(X, take & nt)["trades"]; T = T[T.status == "traded"].sort_values("ts")
    ts = [t0] + list(T.ts); eq = np.r_[10000, 10000 + T.pnl.cumsum().to_numpy()]
    ax.step(ts, eq, where="post", color=col, lw=1.6)
    ax.text(t1, eq[-1], f"  {name}  ${eq[-1]:,.0f}", va="center", ha="left", color=INK, fontsize=6.5)
    ax.plot([ts[-1], t1], [eq[-1]] * 2, color=col, lw=1.6)
ax.set_ylabel("Account excl. top 1% ($)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.1f}k"))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=6))
ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
fig.savefig(OUT / "equity.pdf", bbox_inches="tight"); fig.savefig(OUT / "equity.png", dpi=200, bbox_inches="tight")

# ---- Figure 2
S = pd.read_csv(C.OUT / "short_hold.csv")
S = S[(S.block == "final") & (S["filter"] == "all tokens") & (S["exit"] == "r5")].reset_index(drop=True)
lab = ["Right after\ncreator's buy\n(block 0)", "First block\nopen to\noutsiders", "After\nblocks 0–1", "After\nblocks 0–2", "At 10 s"]
fig, ax = plt.subplots(figsize=(3.1, 1.9))
x = np.arange(len(S)); y = 100 * S["mean"].to_numpy()
ax.bar(x, y, width=0.6, color=[BLUE] + [GREY] * 4, edgecolor="white", linewidth=1)
ax.errorbar(x, y, yerr=[y - 100 * S.lo, 100 * S.hi - y], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
ax.axhline(0, color=INK2, lw=0.6)
for xi, yi, lo, hi in zip(x, y, 100 * S.lo, 100 * S.hi):
    ax.text(xi, hi + 0.6 if yi > 0 else lo - 0.6, f"{yi:+.1f}%".replace("-", "−"), ha="center", va="bottom" if yi > 0 else "top", fontsize=7, color=INK)
ax.set_xticks(x, lab, fontsize=6.5); ax.set_ylabel("Mean return per trade (%)"); ax.set_ylim(-18, 8)
ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
fig.savefig(OUT / "entry_block.pdf", bbox_inches="tight"); fig.savefig(OUT / "entry_block.png", dpi=200, bbox_inches="tight")
print("ok", S[["entry", "n", "mean"]].round(3).to_string())
