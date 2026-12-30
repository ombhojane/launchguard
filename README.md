# LaunchGuard

[![Dataset](https://img.shields.io/badge/Hugging%20Face-dataset-yellow?logo=huggingface)](https://huggingface.co/datasets/ombhojane/launchguard)
[![Code license](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)

Code for the paper **"An LLM Trading Agent That Protects Capital in Memecoin Markets"**.

LaunchGuard is an LLM agent that decides whether to buy a new Pump.fun token five minutes after it leaves the launchpad and starts trading in an open pool. An LLM analyst reads the token's facts and eight similar past launches. Rules written in code limit what it can do: the LLM can block a trade but can never start one. We replay the agent with a virtual $10,000 account on tokens launched after the LLM was released. No real money is traded.

<p align="center"><img src="figures/launchguard_flow.png" width="720" alt="LaunchGuard: token facts feed a risk model and an LLM analyst; a veto rule, hard limits and a circuit breaker decide whether to buy"></p>

## What we found

- **The LLM alone cannot judge risk.** It scores 0.40 AUROC with a basic prompt (0.5 is guessing). With similar past cases and a precise question it reaches 0.74, about the same as a trained risk model (0.73). It adds nothing on top of that model.
- **No version of the agent makes money** once the luckiest 1% of tokens is removed.
- **Restraint protects the account.** The full agent keeps 95.5% of its capital, against 76.7% for the risk model alone. Never trading keeps 100%.
- **Token creators can attack the agent.** A fake "system note" in the token description changes the LLM's answer for 81–90% of tokens. Cleaning the text stops this attack, and the veto rule caps the damage at 10%.
- **Why nothing pays.** Across 2.21 million launches, the profit goes to wallets that buy in the same block as the token's creation.

Period 2 test set, mean of three LLM runs, starting from $10,000:

| Version | Trades | Account without the top 1% of tokens | Max drawdown |
|---|---:|---:|---:|
| Never trade | 0 | 10,000 | 0% |
| Buy everything | 507 | 1,998 | 80% |
| Risk model only | 183 | 7,667 | 10.0% |
| LLM only | 63 | 9,313 | 4.9% |
| Veto rule | 59 | 9,353 | 3.7% |
| LLM + circuit breaker | 50 | 9,586 | 4.6% |
| **LaunchGuard** (veto rule + circuit breaker) | 50 | 9,551 | 3.4% |

## Quick start

This reproduces the table above. It takes under a minute and needs no API key, because every LLM answer used in the paper is saved in the dataset. We tested it with Python 3.12.

```bash
git clone https://github.com/ombhojane/launchguard
cd launchguard
pip install -r requirements.txt
hf download ombhojane/launchguard --repo-type dataset --local-dir data \
  --include "period2/scored_paths.parquet" \
  --include "period2/final_thresholds.json" \
  --include "period2/llm_gpt-5.4-nano_v6_llm_r*.jsonl"
python src/agent_full.py
```

For everything else, download the full dataset (about 780 MB):

```bash
hf download ombhojane/launchguard --repo-type dataset --local-dir data
```

To keep the data somewhere else, set `LAUNCHGUARD_DATA` to that folder.

## How it works

1. **Token facts** (`card.py`): what was known at the decision time, such as price path, pool depth, volume, buys and sells.
2. **Risk model** (`baselines.py`): LightGBM estimate of the chance that the price halves within the hour.
3. **Similar past launches** (`memory.py`): the 8 nearest training tokens and what happened to them.
4. **LLM analyst** (`analyst.py`): `gpt-5.4-nano` reads 1 and 3 and returns a chance of collapse and red flags.
5. **Veto rule** (`agent_full.py`): buy only if both the risk model and the LLM rate the token safe.
6. **Hard limits** (`sim.py`, `config.py`): pool depth, position size, price-jump check, stop-loss, one-hour exit.
7. **Circuit breaker** (`agent_full.py`): stop buying while the agent's own trades of the last 24 hours lose money on average.

`sim.py` replays the account. A decision made on one snapshot is executed on the next, against the recorded pool depth, with a 1.25% fee each way and $0.20 per transaction.

## Reproduce the paper

Run scripts from the repository root. Most finish within two minutes on a laptop; `launch_eval.py` takes longer. Period 1 (19 Jun – 14 Jul 2026) is the default; put `DATASET=p2` in front for period 2 (8 Aug – 8 Oct 2026).

| Result | Command |
|---|---|
| Leak test: later data cannot change a decision | `python src/test_leakage.py` |
| Prompt versions, AUROC (held-out / development) | `python src/iterate.py check v2,v4,v6 llm` / `python src/iterate.py dev v2,v3,v4,v6 llm` |
| LLM critic and bull–bear debate | `python src/agents.py` |
| Does the LLM add skill to the risk model? | `python src/llm_added_value.py` |
| Token names as a signal | `python src/names.py` |
| Red flags checked against the facts | `python src/faithfulness.py` |
| Period 1, account of each version | `python src/final_eval.py` |
| Period 2, planned versions, attack and transfer | `DATASET=p2 python src/run_p2.py final,redteam,transfer` |
| **Full agent, main table and tuning-set table** | `python src/agent_full.py` |
| Circuit breaker and profit estimator, all tokens | `DATASET=p2 python src/agent_v2.py` |
| Entry-time and holding-time stress test | `DATASET=p2 python src/stress.py` |
| Attacks by type and defence (tuning set) | `python src/redteam_eval.py` |
| Giant buys: share of gains, and a strategy built on them | `python src/whale_tail.py`¹, `python src/whale_edge.py` |
| Market patterns | `python src/market_findings.py` |
| Launch phase: models, trader rules | `python src/launch_eval.py`, `python src/launch_rules.py` |
| Launch phase: transaction details, social links and news | `python src/tx_eval.py`, `python src/social_eval.py` |
| Creators' track record and first buy | `python src/creator_history.py` |
| Returns by entry block | `python src/short_hold.py`¹ |
| Copying profitable wallets; who earns in block 0 | `python src/copy_trade.py`¹, `python src/wallet_study.py`¹ |
| Figures | `python src/figs.py` |

¹ Needs wallet-level tables that we do not redistribute. Rebuild them as described below. The result files of the paper are in the dataset, except for `wallet_study.py`, which prints its results.

In the code, `train`, `tune` and `final` are the training, tuning and test sets, and `el` marks tokens that pass the hard limits.

**New LLM calls.** Saved answers are reused. A call is made only for a token, prompt or run that is not in the dataset; set `OPENAI_API_KEY` for that. All 32,039 calls of the study cost about $24. LLM answers vary from run to run, so new runs will differ slightly. `promptguard.py` needs `GROQ_API_KEY`.

## Rebuild the data from the source

You do not need this to reproduce the main results. The period 2 source is 363 GB; `pipeline/` streams it file by file and keeps only what the replay needs. We used a cloud machine.

```bash
cd pipeline
python pipeline.py all --out out --raw raw        # graduations, snapshots, launchpad facts
python pool_stats.py out                          # swap statistics per pool
python launch.py all --out out --raw raw          # first hour of every launch
python txjoin.py out raw                          # signers, tips, priority fees, transfers
python meta_fetch.py out                          # token metadata (links may have died since)
```

Then put `snaps`, `pre`, `sol_usd` and `whale_wallets` (`.parquet`) in `data/raw/period2/`, and `cmeta`, `graduates`, `early_sample`, `early_grad`, `wallet_day`, `txm_early`, `xfer_early` and `meta_json` in `data/raw/launch/`. `sol_usd.parquet` holds the daily SOL price in USD (columns `ts`, `sol_usd`); we took it from CoinGecko and do not redistribute it.

## Limits

- This is a replay. It cannot show how other traders would react to the agent's orders.
- It covers one launch platform, about three months and one LLM family.
- Prompts and thresholds were fixed before the test data was scored ([period 1](docs/freeze_period1.md), [period 2](docs/plan_period2.md)). The circuit breaker, the profit estimator and the view without the top 1% were added later.
- The data ends before Pump.fun's fee on creation-block buys, announced for December 2026.
- A known bug is kept so that the tables reproduce: `cr_past_grad` in the launch models is always 0. The correct count is in the dataset as `cr_grad_before`; refitting with it changed no conclusion.

## Data sources and licences

The code is under the [MIT licence](LICENSE). The [dataset](https://huggingface.co/datasets/ombhojane/launchguard) is under CC BY 4.0 and is derived from:

- Period 1: [Pumpfun Memecoin Corpus](https://huggingface.co/datasets/jocry/Pumpfun_Memecoin_Corpus) by jocry.
- Period 2: [Pumpfun v2 dataset](https://huggingface.co/datasets/Slinky21/Pumpfun_v2_dataset). Data provided by [Slink21]. Pumpfun Solana Dataset (2026).

## Citation

```bibtex
@misc{malave2026launchguard,
  title        = {An {LLM} Trading Agent That Protects Capital in Memecoin Markets},
  author       = {Malave, Sachin and Khemani, Bharti and Kolekar, Uttam and Nikam, Rushikesh and Bhojane, Om and Amin, Mihir and Bokand, Sairaj and Bhalekar, Shreyas},
  year         = {2026},
  howpublished = {\url{https://github.com/ombhojane/launchguard}}
}
```

## Responsible use

This is research code, not financial advice and not a trading bot: it has no wallet and sends no orders. The attack texts are standard injection patterns, published so that others can defend against them. Please do not put them in real tokens. We used Claude (Anthropic) to help write and run the analysis code.
