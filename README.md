# Cost-Aware Multi-Model Inference Router (CAMIR)
### CMPE 295A: Phase 1 & Phase 2 Project Repository

**Team:** Abhishek Darji, Aniket Anil Naik, Tamizh Selvan Manivannan  
**Institution:** San José State University — MS Software Engineering  
**Advisor:** Prof. Vijay Eranti  
**Course Scope:** CMPE 295A (Phase 1: Skeleton & Contracts; Phase 2: Trace-First Data Pipeline & Baselines)  

---

## 1. Project Overview & Research Context

**CAMIR** is a scientifically grounded, cost-aware dynamic inference router designed for local-plus-hosted hybrid deployments. It routes user queries dynamically between efficient on-device Small Language Models (SLMs) running locally on Apple Silicon (M-series) via Apple's MLX framework and large hosted models accessed through pay-per-token APIs.

### Core Research Contributions & Scope in CMPE 295A (Phases 1 & 2)
1. **Trace-First Replay Methodology:** Every policy, confidence threshold, and guarantee is evaluated by replaying cached outputs over standardized datasets. Traces are collected once with microsecond timing and exact token accounting, eliminating duplicate API costs.
2. **Escalation Tax Formalization (C1):** In confidence-gated cascades, if a small model's completion fails verification, escalating to the large model discards the small model's generation. We formalize the *escalation tax* $W = c_S + g + c_L$ in terms of dollars, seconds, and Joules.
3. **Hardware Portability & Pluggable Energy Tracking:** Explicit separation of energy accounting plugins across Apple Silicon (via calibrated active profiles or `powermetrics`), NVIDIA GPUs, Linux RAPL, and cloud tiers.
4. **Invariant Prose Perturbations:** Deterministic, reproducible noise generation (typos, casing/punctuation removal, irrelevant context) preserving core ground-truth invariants (multiple choice options, math numbers, code signatures).
5. **Group-Aware Splitting:** Guaranteed zero test leakage between clean prompts and their perturbed twins.
6. **Multi-Tier Characterization & 8 Baselines:** Complete characterization across 11 benchmark datasets and 8 foundational routing policies (Always-Small, Always-Medium, Always-Large, Random-Mix, Oracle, Logprob-Cascade, Complexity-Router, Feature-Router).

---

## 2. Multi-Tier Model Architecture

CAMIR structures inference into three distinct tiers:

| Tier | Model Identifier | Execution Engine | Quantization / Format | Memory (RAM / VRAM) | Role in CAMIR |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Small Tier** | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | Apple MLX-LM (Metal) | 4-bit Group-Quantized | ~880 MB | Default fast first-pass generator; provides token log-probs & top-2 margins |
| **Medium Tier** | `mlx-community/Qwen2.5-7B-Instruct-4bit` | Apple MLX-LM (Metal) | 4-bit Group-Quantized | ~4.3 GB | Intermediate baseline and local fallback verifier for Policy P5 |
| **Large Tier** | `accounts/fireworks/models/qwen2p5-72b-instruct` | Fireworks AI REST API | FP16 Hosted (Remote) | N/A (Cloud hosted) | Gold-standard benchmark ceiling; provides high-accuracy fallback |

---

## 3. Model Configurations, Prompt Engineering & Finetuning Strategy

### 3.1 Finetuning Strategy
> [!IMPORTANT]
> **No LLM weights are finetuned in CMPE 295A (Phases 1 & 2).**  
> CAMIR deliberately relies on frozen, off-the-shelf instruction-tuned models (`Qwen2.5-Instruct` family). Here is why:
> 1. **Scientific Benchmark Comparability:** Using standard frozen weights ensures that downstream evaluations on ARC-Easy, MMLU, GSM8K, and HumanEval accurately reflect published baselines.
> 2. **Deterministic Confidence Signals:** Log-probabilities and top-2 logit margins must reflect natural epistemic uncertainty rather than calibration artifacts induced by small-dataset fine-tuning.

### 3.2 Generation Parameters & Greedy Decoding
To eliminate non-deterministic sampling variance across all tiers, generation is locked to **greedy decoding**:
* `temperature = 0.0`: Completely deterministic output selection (argmax over logits).
* `seed = 42`: Fixed seed for MLX random number generators and hosted API providers.
* `max_tokens = 64` (smoke set) or task-specific maximums (e.g., 512 for code completion).
* `cache_disabled = True`: Prompt and KV caches are deliberately bypassed/cleared prior to latency measurements to ensure reported Time-To-First-Token (TTFT) and decode latencies are honest and cold-start isolated.

### 3.3 Prompt Template Standardization
Prompts are wrapped using standardized instruct templates matching each model's tokenizer:
* **Multiple Choice (ARC-Easy, MMLU, MMLU-Pro):** Formatted with explicit option letters `(A), (B), (C), (D)` ending in `Answer:`. The router records the isolated log-probability of the choice token in `answer_token_logprob`.
* **Math Word Problems (GSM8K, MATH-500):** Multi-step chain-of-thought formatted to conclude with `#### <final_answer>` or `\boxed{...}`.
* **Code Completion (HumanEval, BigCodeBench):** Pure function signature and docstring with unit tests evaluated inside an isolated runner.

### 3.4 Reproducible Configuration Hashing (`config_hash`)
Every execution row is indexed by an immutable 16-character SHA-256 hash computed over 7 canonical parameters:
```python
normalized_config = {
    "model_id": "mlx-community/qwen2.5-1.5b-instruct-4bit",
    "quantization": "4bit",
    "max_tokens": 64,
    "temperature": 0.0,
    "seed": 42,
    "prompt_template": "chat_instruct",
    "library_versions": {"mlx": "0.22.0", "python": "3.11.13", "openai": "1.52.0"},
}
```
If any parameter changes (including library versions), the system computes a new hash, preventing corrupted trace replaying.

---

## 4. Environment & Hardware Prerequisites

* **Hardware:** Apple Silicon Mac (M1/M2/M3/M4). Verified on **Apple M4 (10 cores, 16.0 GB Unified Memory)**.
* **OS:** macOS Sonoma (14.0+) or macOS Sequoia (15.0+).
* **Package Manager:** [`uv`](https://github.com/astral-sh/uv) (strongly recommended) or standard Python 3.11+.

### 4.1 Environment Installation
Install the pinned virtual environment with all development packages:

```bash
# Using Makefile (recommended)
make setup

# Or manually using uv:
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 4.2 Hosted API Configuration (Fireworks AI / Offline Default)
By default, CAMIR operates in **offline mock mode** for the large tier if no API key is provided, allowing you to run all tests and smoke pipelines without internet access or spending credits.

To run against **Fireworks AI** for the large tier (`Qwen2.5-72B-Instruct`):
1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Fireworks API key (from [fireworks.ai/account/api-keys](https://fireworks.ai/account/api-keys)):
   ```env
   FIREWORKS_API_KEY=your_actual_fireworks_api_key_here
   ```
3. CAMIR automatically detects `FIREWORKS_API_KEY`, points to `https://api.fireworks.ai/inference/v1`, and routes requests to `accounts/fireworks/models/qwen2p5-72b-instruct` (tariff: \$0.90 / 1M prompt & completion tokens).

*(Optional: You can also use other OpenAI-compatible endpoints by setting `OPENAI_API_KEY` and `OPENAI_BASE_URL` in `.env`).*

---

## 5. Phase 1 Execution Guide (Step-by-Step)

Phase 1 establishes the skeleton contracts, storage engines, feasibility spikes, and benchmark datasets:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Phase 1 Execution Workflow                      │
├───────────────────┬───────────────────┬───────────────────┬────────────┤
│      Step 1       │      Step 2       │      Step 3       │   Step 4   │
│    Unit Tests     │   Dataset Prep    │    Spikes S1-S3   │ Smoke Gate │
│    `make test`    │    `make data`    │ `make spike1/2/3` │`make smoke`│
└───────────────────┴───────────────────┴───────────────────┴────────────┘
```

### Step 1: Run Unit Tests
Verifies schema contracts, SQLite storage operations, hand-computed accounting math, and config hashing:
```bash
make test
```
* **Direct command:** `.venv/bin/pytest tests/ -v`

### Step 2: Download & Stratify Benchmark Corpus
Downloads the primary benchmark sources and partitions them into standardized splits:
```bash
# Downloads primary sources (ARC-Easy, MMLU, GSM8K, HumanEval, etc.)
make data

# Full dataset build including Phase 2 group-aware augmented corpus with noisy twins
make data-full
```

#### Dataset Sources

| # | Dataset | HF Hub ID | Task Type | Scorer | Prompts |
| :- | :--- | :--- | :--- | :--- | :---: |
| 1 | **ARC-Easy** | `allenai/ai2_arc` | Science MC (4 choices) | `multiple_choice` | 400 |
| 2 | **MMLU** | `cais/mmlu` | Knowledge MC, 57 subjects | `multiple_choice` | 400 |
| 3 | **GSM8K** | `openai/gsm8k` | Math word problems | `math` | 400 |
| 4 | **HumanEval** | `openai/openai_humaneval` | Python code generation | `code` | 164 |
| 5 | **MATH-500 (L4–L5)** | `lighteval/MATH` | Hard competition math | `math_latex` | ≤500 |
| 6 | **MMLU-Pro** | `TIGER-Lab/MMLU-Pro` | Harder MC (up to J choices) | `multiple_choice` | 400 |
| 7 | **BigCodeBench** | `bigcode/bigcodebench` | Code with library calls | `code` | 150 |
| 8 | **WildChat** | `allenai/WildChat-1M` | Real messy chat prompts | `pairwise_judge` | 250 |
| 9 | **IFEval** | `google/IFEval` | Instruction-following rules | `ifeval` | ~541 |
| 10 | **BFCL (Tool-use)** | `gorilla-llm/BFCL` | Function-call agent tasks | `tool_use` | 200–300 |
| 11 | **Perturbed twins** | _(generated)_ | Noise robustness | _(inherited)_ | ~300 |

#### Scorer Types

| Scorer | Datasets | How Answers Are Checked |
| :--- | :--- | :--- |
| `multiple_choice` | ARC-Easy, MMLU, MMLU-Pro | Exact letter match (A–J), regex extraction |
| `math` | GSM8K | Numerical extraction and ±1e-4 float comparison |
| `math_latex` | MATH-500 | `\boxed{...}` extraction, normalized string then numeric match |
| `code` | HumanEval, BigCodeBench | Sandboxed subprocess unit test execution with 2.0s timeout |
| `ifeval` | IFEval | Scripted rule constraints (all constraints must pass) |
| `pairwise_judge` | WildChat | Pairwise prompt evaluator / non-empty response validator |
| `tool_use` | BFCL | JSON function-name + argument key/value match |

#### Splits Generated

| File | Prompts | Purpose |
| :--- | :--- | :--- |
| `data/smoke_20.jsonl` | ≤20 | Phase 1 smoke gate (2 per dataset) |
| `data/train.jsonl` | 40% | Router training split |
| `data/calibration.jsonl` | 20% | Conformal risk calibration split |
| `data/test.jsonl` | 40% | Out-of-sample evaluation split |
| `data/train_group.jsonl` | 60% (incl. twins) | Phase 2 group-aware train split |
| `data/calibration_group.jsonl` | 20% (incl. twins) | Phase 2 group-aware calibration split |
| `data/test_group.jsonl` | 20% (incl. twins) | Phase 2 group-aware test split |
| `data/heldout_group.jsonl` | IFEval rows only | Reserved OOD dataset-shift test split |
| `data/dataset_manifest.json` | — | Per-dataset prompt counts and scorer mapping |
| `data/phase2_manifest.json` | — | Phase 2 group-aware partition metadata |

### Step 3: Execute Feasibility Spikes
```bash
# S1: Local MLX-LM Log-probs and Margins
make spike1

# S2: Hosted API, Spend Cap & Idempotent Zero-Cost Caching
make spike2

# S3: Apple Silicon Energy Measurement in Joules
make spike3
```

### Step 4: Phase 1 Smoke Pipeline (Exit Gate)
```bash
# Option A: Fast Dry-Run (Mock Mode)
make smoke-mock

# Option B: Live Multi-Tier Run (Small, Medium, and Large)
make smoke

# Option C: Live Run (Small and Large only)
make smoke-no-medium
```

---

## 6. Phase 2: Trace-First Data Pipeline & Baselines

Phase 2 builds the core replay infrastructure that powers router policies and evaluations without incurring duplicate inference costs.

```mermaid
flowchart LR
    A["Clean Prompts + Perturbed Twins<br/>(camir/data/perturb.py)"] --> B["Group-Aware Splits<br/>(Zero group_id leakage)"]
    B --> C["Resumable Trace Collector<br/>(scripts/collect_traces.py)"]
    C --> D["SQLite / Parquet Trace Store<br/>(Zero-spend idempotent caching)"]
    D --> E["Offline Replay Engine<br/>(camir/replay/engine.py)"]
    E --> F["8 Baselines in Order<br/>(Always-S/M/L, Oracle, Cascade, LiteLLM, Feature)"]
    F --> G["E1 Performance Table<br/>(Quality, Cost, TTFT, TPOT, p50/p95, Joules)"]
```

### 6.1 Key Phase 2 Deliverables & Components

1. **Feasibility Spikes:**
   - **Spike S6 (`spikes/s6_verifier_access.py`):** Evaluates verifier access for Policy P5. Validates that the local Medium 7B tier performs single-pass prefill log-prob scoring on the Small model's completion at ~80–150 ms latency (>5x faster than generation).
   - **Spike S4 (`spikes/s4_moe_agent_feasibility.py`):** Assesses OLMoE router logits availability and benchmarks multi-step on-device tool interaction latency.

2. **Data Augmentation & Group-Aware Splitting:**
   - **Invariant Perturbations (`camir/data/perturb.py`):** Generates deterministic typos, casing/punctuation removal, and irrelevant filler on prose only while strictly preserving task invariants.
   - **Group-Aware Splitting (`scripts/prepare_phase2_data.py`):** Assigns a shared `group_id` across clean base prompts and their noisy twins, stratifying them with mathematical zero-leakage guarantee.
   - **Held-Out Source:** Reserves an IFEval-style instruction-following slice strictly for out-of-distribution dataset shift.

3. **Multi-Task Scoring Engine (`camir/evaluation/scorers.py`):**
   - Exact multiple-choice choice match for ARC, MMLU, and MMLU-Pro.
   - Number and equation extraction for GSM8K and MATH-500.
   - Sandboxed Python subprocess test runner with 2.0s timeouts and no network access for HumanEval.
   - Verifiable rule checkers for instruction following.

4. **Resumable Trace Collector (`scripts/collect_traces.py`):**
   - Indexed strictly by `(prompt_id, tier, config_hash)`.
   - Bypasses already-executed rows to guarantee zero duplicate API payments.
   - Collects verification traces for Policy P5.

5. **Replay Engine & 8 Baselines (`camir/replay/`):**
   - Evaluates policies over pre-collected traces with microsecond resolution.
   - Measures the **Escalation Tax** ($W = c_S + g + c_L$) incurred when a small model's attempt is rejected and rerun on the large tier.
   - Strict rule: **Dollars, seconds, and Joules are NEVER added together.**
   - Generates the standard **E1 Table** (per tier, per source).

### 6.2 Phase 2 Execution Commands

```bash
# 1. Run all unit tests (Phase 1 & Phase 2 test suite)
make test

# 2. Run Spikes S6 and S4
make spike6
make spike4

# 3. Build group-aware augmented corpus with held-out source
make phase2-data

# 4. Run offline trace replay across the 8 baseline policies
make phase2-replay

# 5. Fast dry-run of replay in mock mode (no GPU/API needed)
make phase2-mock

# 6. Complete Phase 2 pipeline (data build + replay)
make phase2
```

---

## 7. Checkpoints & Output Reference

All phase executions automatically store structured `.txt` files in `checkpoints/` so you can review findings, console outputs, and hardware conditions:

```
checkpoints/
├── phase_1/
│   ├── console_logs/
│   │   ├── test.txt              # Pytest console output
│   │   ├── data.txt              # Dataset preparation and split counts
│   │   ├── spike1.txt            # Spike S1 token logs and timings
│   │   ├── spike2.txt            # Spike S2 spend cap & cache hit tables
│   │   ├── spike3.txt            # Spike S3 energy calculations
│   │   └── smoke.txt             # Full smoke test table across tiers
│   └── outputs/
│       ├── spike1_summary.txt    # S1 summary: model load, decode speed, margins
│       ├── spike2_summary.txt    # S2 summary: spend cap, log-probs, idempotency
│       ├── spike3_summary.txt    # S3 summary: active watts, energy per burst
│       └── smoke_summary.txt     # Exit gate validation report (row counts, costs)
└── phase_2/
    └── outputs/
        ├── spike4_summary.txt    # S4 summary: MoE & agent feasibility metrics
        ├── spike6_summary.txt    # S6 summary: verifier access & prefill timings
        └── phase2_summary.txt    # Phase 2 baseline frontier & E1 replay summary
```

---

## 8. Trace Inspection & Replay Verification

Once `make smoke` or `make traces` finishes, trace records are stored in SQLite and Parquet:

### Querying the SQLite Database
```bash
sqlite3 traces/camir_traces.sqlite \
  "SELECT prompt_id, tier, answer_token_logprob, cost_usd, t_total_s, energy_j, energy_method FROM traces LIMIT 6;"
```

### Inspecting Parquet in Python
```python
import pandas as pd

df = pd.read_parquet("traces/smoke_traces.parquet")
print(df[["prompt_id", "tier", "output_tokens", "cost_usd", "t_total_s", "energy_j"]].head())
```

---

## 9. Cleaning & Resetting for a Fresh Re-Run

To wipe all generated trace databases, parquet exports, old logs, and checkpoints for a completely clean re-run:
```bash
make clean-results
```

To clean Python bytecode and pytest caches:
```bash
make clean
```

---

## 10. Complete Command Reference (CMPE 295A)

| Purpose | Make Target | Direct Command | Output Checkpoint |
| :--- | :--- | :--- | :--- |
| **Setup Virtualenv** | `make setup` | `uv venv .venv --python 3.11 && uv pip install -e ".[dev]"` | `checkpoints/phase_1/console_logs/setup.txt` |
| **Run Unit Tests** | `make test` | `.venv/bin/pytest tests/ -v` | `checkpoints/phase_1/console_logs/test.txt` |
| **Prepare Datasets** | `make data` | `.venv/bin/python camir/data/download_and_prep.py` | `checkpoints/phase_1/console_logs/data.txt` |
| **Augment Corpus (Group Splits)** | `make data-full` | `.venv/bin/python scripts/prepare_phase2_data.py` | `data/phase2_manifest.json` |
| **Spike S1 (MLX Logprobs)** | `make spike1` | `.venv/bin/python spikes/s1_mlx_logprobs.py` | `checkpoints/phase_1/outputs/spike1_summary.txt` |
| **Spike S2 (Hosted Cache)** | `make spike2` | `.venv/bin/python spikes/s2_hosted_cache.py --prompts 5` | `checkpoints/phase_1/outputs/spike2_summary.txt` |
| **Spike S3 (M4 Energy)** | `make spike3` | `.venv/bin/python spikes/s3_m4_energy.py` | `checkpoints/phase_1/outputs/spike3_summary.txt` |
| **Spike S4 (MoE & Agent)** | `make spike4` | `.venv/bin/python spikes/s4_moe_agent_feasibility.py` | `checkpoints/phase_2/outputs/spike4_summary.txt` |
| **Spike S6 (Verifier Access)** | `make spike6` | `.venv/bin/python spikes/s6_verifier_access.py` | `checkpoints/phase_2/outputs/spike6_summary.txt` |
| **Phase 2 Data Build** | `make phase2-data` | `.venv/bin/python scripts/prepare_phase2_data.py` | `data/phase2_manifest.json` |
| **Phase 2 Replay (Live)** | `make phase2-replay` | `.venv/bin/python scripts/run_phase2.py` | `checkpoints/phase_2/outputs/phase2_summary.txt` |
| **Phase 2 Replay (Mock)** | `make phase2-mock` | `.venv/bin/python scripts/run_phase2.py --mock` | `checkpoints/phase_2/outputs/phase2_summary.txt` |
| **Phase 2 Complete** | `make phase2` | Runs data build + replay pipeline | `checkpoints/phase_2/outputs/` |
| **Collect Real Traces** | `make traces` | `.venv/bin/python scripts/collect_traces.py --per-dataset 5` | `traces/camir_traces.sqlite` |
| **Smoke Dry-Run (Fast)** | `make smoke-mock` | `.venv/bin/python scripts/run_smoke.py --mock-local` | `checkpoints/phase_1/outputs/smoke_summary.txt` |
| **Smoke Live (3 Tiers)** | `make smoke` | `.venv/bin/python scripts/run_smoke.py` | `traces/camir_traces.sqlite` & `checkpoints` |
| **Smoke (Small & Large)** | `make smoke-no-medium` | `.venv/bin/python scripts/run_smoke.py --skip-medium` | `traces/camir_traces.sqlite` |
| **Reset Earlier Results** | `make clean-results` | `rm -f traces/*.sqlite traces/*.parquet logs/*.log` | Wipes traces, logs & checkpoint files |
| **Clean Pytest Caches** | `make clean` | `rm -rf .pytest_cache/ htmlcov/` | Cleans temporary cache dirs |

---

## 11. Project Roadmap: Transition to CMPE 295B

The remaining research contributions are scheduled for implementation in the second semester (CMPE 295B):

* **Phase 3 (CMPE 295B): Live Router, Tax-Aware Core, Guarantees & Experiments**
  * Policy P3 (Pre-generation skip-rule classifier).
  * Policy P4 (Mid-stream early-abort hook).
  * Policy P5 (Verifier-based escalation with local 7B prefill pass).
  * Conformal risk calibration ($\mathbb{E}[L] \le \alpha$) and adaptive drift recalibration.
  * Closed-form 2D Regime Map ($\rho, e$) optimization.
  * Live OpenAI-compatible router server (`/v1/chat/completions`).

* **Phase 4 (CMPE 295B): System Under Load, Portability & Riskier Contributions**
  * Discrete-event queue load simulator (M/G/1 queue modeling on Metal GPU + concurrency-capped hosted API).
  * Secondary hardware profiling (CPU-only vs Metal GPU).
  * MoE internal gating entropy and instability signals (C2).
  * Multi-step agentic trajectory routing controller (C4).
  * Packaging and research trace release.
