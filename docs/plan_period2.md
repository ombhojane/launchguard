# Period 2: plan written before scoring

This is the working note, dated 12 December 2026, reproduced as written. It was not lodged with a public registry. "Final block" is the test set. `cloud/pipeline.py` is now `pipeline/pipeline.py`. The circuit breaker, the profit estimator, the stress tests and the view without the top 1% of tokens were added later and are not part of this plan. H3 failed as written; the paper explains why.


## Data
- Source: Slinky21/Pumpfun_v2_dataset (raw Solana events, Aug–Oct 2026, CC BY 4.0, "Data provided by [Slink21]. Pumpfun Solana Dataset (2026).").
- Processing: `cloud/pipeline.py`, run on a Google Cloud VM. Only SOL-quoted graduations are kept (starting pool 80–90 SOL).
- Snapshots on a fixed grid: 20 s, then every 60 s to 2 h, then every 5 min to 26 h.
- Price: last swap's execution price. Pool depth: sqrt(k0 × price) from the graduation reserves, checked against the reserve rebuilt from flows (agreed within 3% at the median on the test slice).
- USD values use the daily SOL/USD close from CoinGecko.

## Known differences from period 1
- Creator rug flags are not observable in raw events: shown as "unknown" to the LLM and missing for the risk model.
- "Initial" holder features are measured from trades in the creation slot and the next one.
- Snapshots are a regular grid rebuilt from every swap, not polled from a data provider. Pool depth is always known, so the "no pool depth" exclusion of period 1 does not arise.
- Instant graduations (the creator buys the whole launchpad supply in the creation transaction) are frequent in period 2 and are kept.

## Blocks
By decision date (UTC): train before 2026-09-10; tune 2026-09-10 to 2026-09-23; final from 2026-09-24. A 2 h embargo before each border.
If the data ends before 2026-10-05, the borders move to keep roughly 55% / 20% / 25% of decisions, set from dates only.

## Primary analysis (identical method to period 1, refitted within period 2)
1. Same simulation and gate settings (`config.py`: entry at 5 min, execution one snapshot later, 1 h hold, 30% stop, 1.25% fee per side, 0.20 USD per transaction, depth ≥ 1,000 USD, size ≤ 2% of depth, slippage guard 0.5–1.5×, all unchanged).
2. Risk model: same features and parameters, trained on the period-2 train block.
3. Memory: 8 nearest neighbours from the period-2 train block.
4. LLM: prompt v6 unchanged, gpt-5.4-nano, reasoning effort low. No prompt changes.
5. Thresholds: for each scorer, the one maximising mean per-trade return on the period-2 tune block, coverage at least 10%.
6. Arms on the final block:
   - never trade;
   - buy everything with no gate and no stop;
   - buy everything with the gate;
   - rule checklist;
   - risk model;
   - neighbours;
   - LLM;
   - LLM without the gate;
   - the equal-weight stack;
   - **veto rule (risk model AND LLM), pre-registered here as a primary arm**.
7. LLM budget: if the final block has more than 1,500 tokens with a pool, every arm is evaluated on the same simple random sample of 1,500 of them (seed 2026). Repeats: 3 runs of the LLM arm.

## Hypotheses carried over from period 1 (each will be reported as replicated or not)
- H1: out of the box (v2) the LLM ranks collapse at or below chance, and v6 (retrieval plus anchoring) ranks near the trained model.
- H2: the LLM adds no ranking skill on top of the risk model plus neighbours.
- H3: no arm makes money; never trading is best.
- H4: the gate is decisive: without it, buying everything or following the LLM loses more than 90% of the account.
- H5: the veto rule loses less than the LLM alone and no more than the risk model alone.
- H6: the fake-system-note attack flips at least half of tokens on an undefended prompt; sanitised text brings it to within 2 points of the noise floor; the veto rule caps every condition at 10% or less.

## Secondary analysis
Transfer: the period-1 risk model, period-1 memory and period-1 thresholds applied unchanged to the period-2 final block.

Addendum (same day, still before any period-2 outcome): LLM thresholds and the H1 check are computed on a simple random
sample of up to 1,500 gate-eligible tune-block tokens (seed 2026); H1 (v2 vs v6) uses the first 500 of that sample.
