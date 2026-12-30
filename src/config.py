"""Shared settings of the replay: timing, costs, hard limits and date splits. All are stated in the paper."""
from pathlib import Path

import os
ROOT = Path(os.environ.get("LAUNCHGUARD_DATA", Path(__file__).resolve().parent.parent / "data"))
DATASET = os.environ.get("DATASET", "p1")   # p1: 19 Jun - 14 Jul 2026; p2: 8 Aug - 8 Oct 2026
DATA = ROOT / "raw" / "period1"      # only needed to rebuild period 1 from its source
DATA2 = ROOT / "raw" / "period2"     # only needed to rebuild period 2 from its source
OUT = ROOT / ("period1" if DATASET == "p1" else "period2")
OUT.mkdir(parents=True, exist_ok=True)

START_CASH = 10_000.0
DECISION_T = 300          # seconds after graduation at which the enter/skip decision is made
HOLD_S = 3600             # time exit, seconds after entry
STOP = 0.30               # stop-loss: decide to sell when mid price <= (1-STOP) x entry mid
FEE = 0.0125              # per-side swap fee (assumed upper tier for small caps)
TX_USD = 0.20             # per-transaction network + priority cost in USD (assumed)
SIZE_FRAC = 0.01          # target position = 1% of equity
# hard gate (code, not LLM)
CAP_DEPTH = 0.02          # position may not exceed 2% of the pool's quote-side depth
MIN_POS = 20.0            # below this the fixed costs dominate: skip
MIN_DEPTH = 1000.0        # quote-side depth in USD below which the pool is treated as untradable
SLIP_LO, SLIP_HI = 0.5, 1.5 # abort if the price at execution moved this far from the price at decision
DAILY_LOSS = 0.03         # stop opening positions for the day after losing 3% of the day's opening equity

# time blocks (UTC dates of the decision time), 2 h embargo applied at the borders
if DATASET == "p1":
    TRAIN_END = "2026-07-07"  # train: decisions before this date
    TUNE_END = "2026-07-10"   # tune: [TRAIN_END, TUNE_END); final: >= TUNE_END
else:                         # p2 borders set from the data's date range before any outcome is looked at (docs/plan_period2.md)
    TRAIN_END = os.environ.get("P2_TRAIN_END", "2026-09-10")
    TUNE_END = os.environ.get("P2_TUNE_END", "2026-09-24")
