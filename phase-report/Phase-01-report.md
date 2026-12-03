# Phase 1 Report — Skeleton, Contracts and Feasibility Spikes

**Project:** Cost-Aware Multi-Model Inference Router (CAMIR)
**Authors:** Abhishek Darji, Aniket Anil Naik, Tamizh Selvan Manivannan
**Institution:** San José State University — MS Software Engineering
**Advisor:** Prof. Vijay Eranti
**Date:** December 2, 2026
**Hardware:** Apple M4 (10 cores, 16 GB unified memory), macOS, Python 3.11

> Every number in this report comes from a run recorded in `logs/` and `checkpoints/phase_1/`. This report replaces an earlier draft whose numbers could not be reproduced from the code.

---

## 1. Goal

Coding Plan v3, Phase 1: *one prompt runs through one tier and produces one complete, validated trace row*, plus the closure checklist (section 4 of the plan). Every later phase replays cached model outputs. Phase 1 therefore fixes the trace contract, the measurement rules and the cache before any routing is built on them.

## 2. Tiers

| Tier | Model | Where it runs | Cost |
|---|---|---|---|
| small | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | local, MLX-LM on Apple Silicon | $0 |
| medium | `mlx-community/Qwen2.5-7B-Instruct-4bit` | local, MLX-LM; also the P5 fallback verifier | $0 |
| large | `accounts/fireworks/models/qwen3p8-max` (Qwen 3.8 Max) | hosted, Fireworks AI (OpenAI-compatible API) | $2.00 / $6.00 per 1M input / output tokens |

**Choice of the large model.** The proposal named Qwen2.5-72B, but it is no longer served on Fireworks without a dedicated deployment (the API returns 404). Of the models this account can call, Qwen 3.8 Max keeps the whole ladder in the Qwen family. It is a reasoning model, so we call it with `reasoning_effort=none`. Without that setting it spends its token budget "thinking" and returns empty answers, which is what an earlier S2 attempt showed. The setting is part of the config hash.

**Prices** come from Fireworks' public model page and are set in `.env` (`HOSTED_PRICE_*`). They should be checked against the account's billing page.

## 3. Contracts and measurement rules

**Trace contract** (`camir/traces/schema.py`). Every call produces a `TierResult`, which is stored as a `TraceRow` containing:
- **Identity:** prompt id, group id, dataset, tier, model and `config_hash`.
- **Text:** the prompt, the output and the finish reason.
- **Confidence signals:** per-token log-probs, mean and minimum log-prob, mean top-1 minus top-2 margin, and, for multiple-choice prompts, the log-prob of the answer letter, stored separately.
- **Three accounting dimensions, never added together:**
  - **Dollars:** `cost_usd`.
  - **Seconds:** load (kept separate), prefill, TTFT, decode, total and TPOT.
  - **Joules:** `energy_j` plus `energy_method`, which is `estimated`, `measured` or `none`.
- **Run conditions:** `cache_disabled`, `thermal_state` and `hardware_profile` on every row.

A separate `VerificationRow` records a verifier scoring another tier's answer in one prefill pass. It is used in Phase 2 and Phase 3.

**Config hash** (`camir/utils/hashing.py`) covers:
- the model, quantization and backend;
- max tokens, temperature and seed;
- the prompt template version and the hardware profile;
- the versions of the libraries that can change outputs (mlx, mlx-lm, transformers);
- the hosted `reasoning_effort` setting.

A unit test checks that changing any one of these changes the hash.

**Storage** (`camir/traces/store.py`): SQLite with a unique key on (prompt_id, tier, config_hash), plus a Parquet export. A row that already exists is never recomputed, so a hosted call is never paid for twice.

**Prompting** (`camir/tiers/prompting.py`): one system prompt and one token budget per task type, identical for every tier, applied through each model's chat template. The budgets are:

| Task type | Max tokens |
|---|---|
| multiple choice | 16 |
| GSM8K | 320 |
| code | 384 |
| IFEval | 384 |
| chat | 256 |

**Timing rules:**
- Time is measured with `perf_counter`.
- Model load time is recorded separately, and one warm-up call is discarded.
- Decoding is greedy (temperature 0), and no prompt cache is used.
- Hosted calls are non-streaming, so their TTFT is recorded as **not measured** rather than estimated.

**Energy:** labelled **estimated** everywhere (12.5 W × wall time on Apple Silicon). Hosted rows carry `none`. Reading `powermetrics` needs root, so measured energy was not attempted.

## 4. Closure checklist (Coding Plan v3, section 4)

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | `make test` and `make smoke`, output saved | Done | `logs/test.log` (43/43 passed at the time of the run), `logs/smoke_run1.log`, `logs/smoke.log` |
| 2 | S2 against the real hosted API with a spend cap, run twice (second run free); record price, latency, log-probs | Done | `checkpoints/phase_1/outputs/spike2_summary.txt` |
| 3 | Energy labelled estimated everywhere | Done | `energy_method` on every row; S3 |
| 4 | Medium-tier adapter, run on the smoke set | Done | `MediumMLXTier`; 20 medium rows in the smoke run |
| 5 | `config_hash` covers model, quantization, max tokens, temperature, template, library versions and `hardware_profile` | Done (also backend and reasoning effort) | `tests/test_traces.py::test_config_hash_covers_every_field` |
| 6 | Answer-token log-prob stored separately for multiple-choice prompts | Done | `answer_token_logprob` column |
| 7 | Thermal state and cache-disabled flag on every timing row | Done | `thermal_state`, `cache_disabled` columns |
| 8 | Accounting test: cost = tokens × price, checked by hand | Done | `tests/test_accounting.py::test_hand_computed_token_cost_accounting` |
| 9 | Portability layer: `hardware_profile` in `TraceRow`; `camir/backends/` (MLX-LM real, llama.cpp stub, vLLM optional stub); energy as a per-profile plug-in | Done (llama.cpp and vLLM are stubs, as planned) | `camir/backends/`, `camir/accounting/energy.py`, `tests/test_backends.py`, `tests/test_energy_plugins.py` |
| 10 | Package skeleton: `pyproject.toml`, `camir` CLI (`calibrate`, `shadow`, `serve` stubs), `--mock` mode with no keys or models | Done | `camir/cli.py`, `camir/tiers/mock.py`, `make smoke-mock`, `tests/test_cli.py` |

The `calibrate`, `shadow` and `serve` commands are reserved. They print "not implemented yet: Phase 3/4" and exit with code 2 instead of producing output.

## 5. Corpus

`data/` holds **2,705 prompts** from 8 public sources, plus a 20-prompt smoke set. Seed 42; see `data/dataset_manifest.json`.

| Source | Prompts | Scorer |
|---|---|---|
| ARC-Easy | 400 | option letter |
| MMLU | 400 | option letter |
| MMLU-Pro | 400 | option letter (A–J) |
| GSM8K | 400 | final number |
| HumanEval | 164 | unit tests |
| BigCodeBench | 150 | unit tests |
| IFEval | 541 | scripted instruction checks |
| WildChat | 250 | none (open-ended; judged in Phase 3) |

The BFCL tool-use set was removed: multi-step tool use (C4) is Phase 4 scope. MATH-500 is not yet included; see the Phase 2 report.

## 6. Results

### 6.1 Smoke pipeline (Phase 1 exit gate)

The run covered 20 prompts (2 per source plus 4 extra) on all three tiers, with the medium tier also verifying each small answer.

| | Run 1 | Run 2 |
|---|---|---|
| Trace rows validated against the contract | 60 | 60 |
| New rows | 58 (2 cached from an earlier aborted attempt) | **0** (all 60 from the cache) |
| Verification rows | 20 | 20 |
| Correct / scorable answers | 40 / 51 | 40 / 51 |

Mean latency per tier on the smoke set:

| Tier | Mean latency | Cost for 20 prompts |
|---|---|---|
| small | 2.4 s | $0 |
| medium | 9.6 s | $0 |
| large | 1.8 s | $0.021 |

The 7B runs locally on a 16 GB laptop, which is why it is the slowest tier.

Sources: `checkpoints/phase_1/outputs/smoke_run1_summary.txt`, `smoke_summary.txt`; databases `traces/smoke_traces.sqlite` and `.parquet`.

### 6.2 Spike S1 — MLX-LM log-probs and margins: passed

| Measurement | Value |
|---|---|
| Model load (isolated) | 2.07 s |
| TTFT | 392 ms |
| TPOT | 21.8 ms/token |
| Total | 851 ms |
| Energy | 10.6 J (estimated) |

Per-token log-probs and top-2 margins are available at every step. Margins separate confident tokens (for example `' of'`, margin 11.4) from uncertain ones (`'The'`, margin 3.0). Source: `spike1_summary.txt`.

### 6.3 Spike S2 — hosted tier, idempotent cache, spend cap: passed (live)

| | Pass 1 (live API) | Pass 2 (cache) |
|---|---|---|
| Rows | 5 new | 0 new |
| Spend | **$0.001572** (cap $0.05) | **$0.000000** |
| Latency | 820–1,235 ms per call | 1.8–2.9 ms per call |

- Log-probs were returned by the provider.
- No outputs were empty, now that `reasoning_effort=none` is set.

Source: `spike2_summary.txt`.

### 6.4 Spike S3 — energy accounting: passed (estimated)

| Workload | Duration | Energy |
|---|---|---|
| Short burst (~16 tokens) | 0.068 s | 0.845 J |
| Medium burst (~64 tokens) | 0.287 s | 3.585 J |

Joules are stored on their own and never combined with seconds or dollars. All energy figures are estimates, not measurements. Source: `spike3_summary.txt`.

## 7. Limitations

- Energy is estimated with a constant-power model, not measured.
- Hosted TTFT is not measured, because calls are non-streaming; only end-to-end latency is known.
- Provider-side prompt caching cannot be switched off. The `cache_disabled` flag refers to our own client.
- Thermal state comes from `pmset` and is coarse. It read "nominal" for every run.
- The llama.cpp and vLLM backends are interface stubs; only MLX-LM executes.

## 8. Reproduce

```bash
make setup          # venv + dependencies + .env template
make test
make smoke-mock     # no models, no key
make spike1
make spike3
make spike2         # needs FIREWORKS_API_KEY / HOSTED_MODEL_ID in .env
make smoke          # run twice: the second run must report 0 new rows
```
