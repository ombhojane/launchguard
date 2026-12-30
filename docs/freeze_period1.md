# Period 1: what was fixed before the test data was scored

This is the working note, dated 12 December 2026, reproduced as written. "Final block" is the test set. File names refer to the working folder: `out/` is now `data/period1/`. The code was later cleaned for release (paths, API keys, comments), so the code hash no longer matches; the prompts, settings and results do.


Written before any LLM call or strategy result on the final block (10–14 Jul 2026 launches).
The no-LLM baselines (step 1) were already run once on the final block; their code is unchanged since.

Frozen:
- Risk model: `out/risk_model.txt`, LightGBM trained on the train block (to 6 Jul).
- Memory: 8 nearest neighbours from the train block's gate-eligible tokens (`memory.py`).
- Analyst: prompt v6 (`analyst.py`), model gpt-5.4-nano, reasoning effort low, run 0.
- Thresholds: for each scorer, the skip threshold maximising mean per-trade return on the tune block, coverage at least 10%.
  Stack: equal-weight rank average of risk model, neighbours and LLM; coverage share chosen the same way.
- Simulation and gate settings: `config.py` as of this file.
- Code hash (config, card, data, sim, baselines, memory, analyst, final_eval): b9e4613ca3a60d04

Choices made on the tune block (not the final block): v6 over v2–v5 (dev split), nano over mini (equal skill, 3× cheaper),
no name features (no signal).
