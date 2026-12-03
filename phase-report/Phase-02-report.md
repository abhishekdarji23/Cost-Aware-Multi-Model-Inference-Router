# Phase 2 Report — Trace-First Data Pipeline and Baselines

**Project:** Cost-Aware Multi-Model Inference Router (CAMIR)
**Authors:** Abhishek Darji, Aniket Anil Naik, Tamizh Selvan Manivannan
**Institution:** San José State University — MS Software Engineering
**Advisor:** Prof. Vijay Eranti
**Date:** December 2, 2026
**Hardware:** Apple M4 (10 cores, 16 GB), tiers as in the Phase 1 report: Qwen2.5-1.5B and Qwen2.5-7B (4-bit, MLX, local), and Qwen 3.8 Max (Fireworks, hosted, `reasoning_effort=none`)

> Every number here comes from `results/phase_2/`, `checkpoints/phase_2/` and `logs/`. Tables are produced by `make replay` from cached traces, so they can be regenerated without calling any model.

---

## 1. Goal

Coding Plan v3, Phase 2: *a cost–quality frontier from cached data, plus every trace later phases need, collected once.* Each prompt is run once on each tier, and the result is stored with its answer, confidence signals, dollars, seconds and joules. Every policy is then evaluated by **replaying** those cached outcomes.

## 2. What was built

| Plan item | Status | Where |
|---|---|---|
| Perturbation generator: typos, lowercase and stripped punctuation, irrelevant filler; prose only (choices, numbers and code signatures untouched); deterministic | Done | `camir/data/perturb.py`; invariant tests in `tests/test_perturb.py` |
| Group-aware split: a clean prompt and its noisy twins share one `group_id`, the split is by group and stratified by source | Done: 0 group leaks | `scripts/prepare_phase2_data.py`, `logs/phase2_data.log`, `data/phase2_manifest.json` |
| Held-out source for the dataset-shift test (E8) | Done: all of IFEval (539 prompts) | `data/heldout_group.jsonl` |
| Scorers for the new sets | Done | `camir/evaluation/scorers.py`, `tests/test_scorers.py` |
| Resumable trace collector cached by (prompt, tier, config_hash) | Done | `camir/traces/collector.py`, `scripts/collect_traces.py` |
| Verification traces: the 7B scores the 1.5B answer in one prefill pass, with its time and energy | Done | `verifications` table; `results/phase_2/verification.md` |
| Service-time records per tier | Done: per-row TTFT, TPOT and total latency | `traces/camir_traces.sqlite`, `results/phase_2/outcomes.csv` |
| Replay engine (quality, $, mean and tail latency, energy) | Done | `camir/replay/engine.py`, `tests/test_replay.py` |
| Baselines, in plan order | Done (all 8) | `camir/replay/baselines.py` |
| Spikes S4 and S6 | Done | `checkpoints/phase_2/outputs/spike4_summary.txt`, `spike6_summary.txt` |
| S5: a live run agrees with replay | Done (30 prompts per local tier) | `checkpoints/phase_2/outputs/s5_fidelity_summary.txt` |

Scorer details:
- Code answers (HumanEval, BigCodeBench) are scored by **running the unit tests** in a subprocess with a timeout.
- 496 of the 539 IFEval prompts are fully covered by the scripted instruction checks.
- WildChat has no ground truth, so it is reported as "not scored" (judging is Phase 3). It is never counted as correct.

**Corpus after Phase 2 data build:**

| Split | Prompts |
|---|---|
| train | 1,803 |
| calibration | 612 |
| test | 631 |
| held-out | 539 |
| **Total** | **3,585** |

This includes 900 noisy twins built from 300 base prompts.

## 3. Trace collection

The collection used a **275-prompt** stratified sample of the test split:
- the first 20 clean prompts of each multiple-choice source and 8 of each math, code and chat source;
- plus all their noisy twins, 183 in total.

Each of the 275 prompts ran on all three tiers, and the 7B verified every small answer:

| Measurement | Value |
|---|---|
| Trace rows | 825 |
| Verification rows | 275 |
| Wall time | 44 min |
| Hosted cost | about $0.21 (275 × $0.000778 per query) |

Source: `logs/collect_traces.log`.

## 4. E1 — per tier, per source

Accuracy is on scorable prompts. Latencies are end-to-end. Energy is **estimated** (12.5 W × time) and applies to local tiers only. Hosted TTFT and TPOT are **not measured** (non-streaming API). Full table: `results/phase_2/e1_table.md`.

| Source | Small acc. | Medium acc. | Large acc. | Small p50 | Medium p50 | Large p50 | Large $/query |
|---|---|---|---|---|---|---|---|
| ARC-Easy (62) | 72.6% | 91.9% | 100.0% | 216 ms | 1.1 s | 826 ms | $0.00033 |
| MMLU (56) | 41.1% | 67.9% | 91.1% | 229 ms | 1.4 s | 816 ms | $0.00038 |
| MMLU-Pro (68) | 20.6% | 23.5% | 61.8% | 370 ms | 1.7 s | 831 ms | $0.00054 |
| GSM8K (32) | 43.8% | 59.4% | 100.0% | 2.6 s | 13.4 s | 1.7 s | $0.00117 |
| HumanEval (20) | 65.0% | 90.0% | 100.0% | 1.4 s | 5.7 s | 2.1 s | $0.00173 |
| BigCodeBench (29) | 3.4%* | 3.4%* | 55.2% | 2.2 s | 9.9 s | 1.9 s | $0.00162 |
| WildChat (8) | not scored | not scored | not scored | 5.6 s | 23.3 s | 2.4 s | $0.00212 |
| **All (275)** | **41.2%** | **55.8%** | **83.5%** | 372 ms | 1.8 s | 899 ms | **$0.00078** |

Local per-token speed: small TPOT 15.7 ms, medium TPOT 64.1 ms. Local TTFT: small 300 ms, medium 1.5 s.

Tail latency (p95 / p99):

| Tier | p95 | p99 |
|---|---|---|
| small | 4.1 s | 6.1 s |
| medium | 18.8 s | 25.5 s |
| large | 2.6 s | 3.5 s |

\* BigCodeBench small and medium scores are being checked; see section 9.

## 5. Baselines (replayed on the same 275 prompts; 267 scorable)

| Policy | Accuracy | $/query | Mean latency | p95 | Local J/query (est.) | Tier mix S/M/L |
|---|---|---|---|---|---|---|
| always-small | 41.2% | $0 | 1.06 s | 4.1 s | 13.3 | 100/0/0 |
| always-medium | 55.8% | $0 | 5.09 s | 18.8 s | 63.6 | 0/100/0 |
| always-large | 83.5% | $0.000778 | 1.30 s | 2.6 s | 0.0 | 0/0/100 |
| random mix (uniform, seed 42) | 60.7% | $0.000245 | 2.53 s | 11.7 s | 26.6 | 36/31/32 |
| **oracle (upper bound)** | **84.3%** | **$0.000197** | 1.63 s | 5.5 s | 16.6 | 58/19/23 |
| log-prob cascade, τ = −0.361 | 53.6% | $0.000125 | 1.31 s | 4.2 s | 13.3 | 75/0/25 |
| log-prob cascade, τ = −0.196 | 65.5% | $0.000307 | 1.61 s | 4.7 s | 13.3 | 49/0/51 |
| log-prob cascade, τ = −0.103 | 79.0% | $0.000579 | 2.02 s | 6.3 s | 13.3 | 25/0/75 |
| complexity router (LiteLLM-style, our re-implementation) | 55.1% | $0.000238 | 2.38 s | 9.4 s | 25.2 | 52/31/17 |
| feature router (p ≥ 0.5, cross-fitted) | 68.9% | $0.000565 | 1.15 s | 2.9 s | 3.8 | 40/0/60 |

How the policies are built:
- **Cascades** run the small model first, then escalate to the large tier when the small model's mean log-prob is below τ. The thresholds are the 25th, 50th and 75th percentiles of the small model's mean log-prob.
- **Feature router:** logistic regression on prompt features predicts whether the small model will be right. It is cross-fitted in 5 folds over `group_id`, so no prompt is scored by a model trained on its own group.
- **Complexity router:** rule-based, inspired by complexity-tier routing in gateways such as LiteLLM. It is our own code, not LiteLLM's.

**Frontier plots** (`results/phase_2/`) show these baselines plus full threshold sweeps for three cascade signals and the feature router:

![accuracy vs $](../results/phase_2/frontier_cost.png)
![accuracy vs latency](../results/phase_2/frontier_latency.png)

**Observations:**
1. **There is room to save.** The oracle matches always-large's accuracy (84.3% vs 83.5%) at about **25% of the hosted cost**, because the 1.5B model already answers 41% of prompts correctly and the 7B model is the cheapest correct tier for a further 19%. This gap is the target for Phase 3.
2. **The escalation tax is visible already.** A cascade pays for the rejected small attempt. At τ = −0.103 it escalates 75% of prompts, and 43% of its total latency is wasted small-model time. This is the effect C1 measures in Phase 3.
3. **On this laptop the 7B is slow.** It is about 4× slower than the hosted model and less accurate, so the medium tier is only worth using where it is clearly right. The plan keeps it mainly as the verifier for P5.

## 6. Verification traces (input to P5, Phase 3)

The 7B scores the 1.5B answer in one prefill pass. **AUROC** is the chance that a right answer scores higher than a wrong one; 0.5 means no signal.

| Source | Small acc. | AUROC, 7B verifier | AUROC, small model's own log-prob | Verify time | 7B generate time |
|---|---|---|---|---|---|
| ARC-Easy | 72.6% | 0.915 | 0.775 | 972 ms | 1,215 ms |
| MMLU | 41.1% | 0.968 | 0.660 | 1,313 ms | 1,584 ms |
| MMLU-Pro | 20.6% | 0.840 | 0.837 | 2,019 ms | 2,020 ms |
| GSM8K | 43.8% | 0.591 | 0.587 | 2,705 ms | 13,944 ms |
| HumanEval | 65.0% | 1.000 | 0.923 | 2,183 ms | 5,791 ms |
| BigCodeBench | 3.4% | 0.857 | 0.571 | 2,742 ms | 10,758 ms |
| **All** | 41.2% | **0.818** | 0.755 | 1,801 ms | 4,402 ms |

**Reading:**
- The verifier separates right from wrong 1.5B answers better than the 1.5B's own confidence does.
- It is weak on GSM8K, where wrong reasoning chains still look fluent.
- For multiple-choice answers, a verification pass costs about as much as letting the 7B answer. Savings from P5 are only possible on long-answer sources such as math and code. Phase 3 (E10) tests this.

## 7. Spikes

**S6 — verifier access.**
- *Hosted:* Fireworks returns log-probs for text we supply (completions with `echo`; 40 scored tokens), so the hosted model could also act as a verifier.
- *Local 7B prefill:* the right answer scored higher in 4/4 hand cases, with a mean margin of +6.6 nats and about 1.2 s per pass.

**S4 — MoE and agent feasibility.**
- *MoE:* the installed mlx-lm ships OLMoE, Qwen2-MoE and Qwen3-MoE model code, and each implements its router as an `nn.Linear`. Router logits can therefore be read by wrapping that layer, so C2 is feasible. An MoE model still has to be downloaded.
- *Agent:* a real two-step tool loop on the 1.5B (model → `CALC(...)` → Python → final answer) parsed the tool call 3/3 times. The final answer was right 2/3 times. The miss was the 16-token answer limit cutting "510" to "51", not a reasoning error. The loop took about 1.2 s per task.
- Both C2 and C4 remain Phase 4 items, as planned.

**S5 — replay vs live (E7).** We re-ran 30 cached prompts per local tier live:

| Tier | Identical text | Same score | Live/cached latency (median) |
|---|---|---|---|
| small | 30/30 | 30/30 | 0.74 |
| medium | 30/30 | 30/30 | 0.68 |

Replay is exact for answers and quality. Replayed latencies run about 30% higher than a live run of one model at a time, likely because both local models were loaded together during collection (see section 9).

## 8. Phase 2 exit criteria (Coding Plan v3)

| Exit item | Status |
|---|---|
| E1 table, per tier and per source | Done, on the 275-prompt sample |
| Replayed frontier plot for the baselines | Done (`frontier_cost.png`, `frontier_latency.png`, `frontier_energy.png`) |
| S5: a live run agrees with replay | Done (30 per local tier; text 100% identical) |
| Verification traces, expanded corpus and chat-slice traces complete | **Partial.** The corpus is built. Traces cover a 275-prompt sample of the test split, including 8 chat prompts, not the full corpus. |

## 9. Limitations and open items

- **Sample size.** Traces cover 275 of the 631 test prompts. The train and calibration splits (needed for Phase 3 thresholds and conformal calibration) have not been traced yet. `make traces` is resumable: raising `PER_DATASET` and pointing it at the other splits extends the same database.
- **BigCodeBench small and medium at 3.4%.** The large tier scores 55% through the same test harness, so the harness runs. The small-model scores are still being checked to confirm whether failures are genuine or come from the harness.
- **Latency fidelity.** Text replay is exact, but replayed local latencies are about 30% pessimistic compared with single-model live runs. We report latencies with this caveat.
- **Multiple-choice token limit.** The hosted model adds an explanation after the letter and hits the 16-token limit on most multiple-choice prompts. Accuracy is unaffected because the letter comes first, but its multiple-choice latency and cost are slightly overstated.
- **Not yet built:**
  - MATH-500 levels 4–5: the loader is fixed, but the data is not yet in the corpus.
  - PII scrubbing of the chat slice.
  - The optional model-written casual-rewrite noise type.
- **Energy** is estimated and local-only. Hosted calls add 0 local joules because provider energy is unknown.
- **Data overlap.** The benchmarks may overlap the Qwen pretraining data, so we rely on comparisons between policies, not absolute accuracy.

## 10. Reproduce

```bash
make phase2-data    # twins + group-aware splits (deterministic)
make spike4
make spike6
make traces         # resumable; ~45 min on an M4 for the 275-prompt sample
make replay         # no model calls; writes results/phase_2/
make s5
```
