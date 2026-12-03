.PHONY: setup hosted-models test smoke-mock smoke spike1 spike2 spike2-mock spike3 phase1 data phase2-data traces spike4 spike6 replay s5 phase2 all clean clean-results

PYTHON = .venv/bin/python
PYTEST = .venv/bin/pytest
# Models are already in the Hugging Face cache; don't hit the network on every load.
RUN = HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 $(PYTHON)
LOGS = logs

# ---------------------------------------------------------------- setup
setup:
	uv venv .venv --python 3.11
	uv pip install -e ".[dev,eval]"
	@test -f .env || cp .env.example .env
	@echo "Done. Fill FIREWORKS_API_KEY / HOSTED_MODEL_ID / HOSTED_PRICE_* in .env for the large tier."

# ---------------------------------------------------------------- Phase 1 (closure)
test:
	@mkdir -p $(LOGS)
	$(PYTEST) tests/ -v 2>&1 | tee $(LOGS)/test.log

smoke-mock:            ## no models, no key: checks the code path end to end
	@mkdir -p $(LOGS)
	$(RUN) scripts/run_smoke.py --mock 2>&1 | tee $(LOGS)/smoke_mock.log

smoke:                 ## real 1.5B + 7B (+ hosted if key in .env); run twice: 2nd run = all cache hits
	@mkdir -p $(LOGS)
	$(RUN) scripts/run_smoke.py 2>&1 | tee $(LOGS)/smoke.log

spike1:                ## MLX log-probs + margins
	$(RUN) spikes/s1_mlx_logprobs.py 2>&1 | tee $(LOGS)/spike1.log

hosted-models:         ## list the hosted models your API key can call (free)
	@$(PYTHON) -c "from camir.tiers.hosted_api import HostedAPITier as H; [print(m.id) for m in sorted(H().client.models.list(), key=lambda m: m.id)]"

spike2:                ## hosted API + cache + spend cap (needs key)
	$(RUN) spikes/s2_hosted_cache.py 2>&1 | tee $(LOGS)/spike2.log

spike2-mock:
	$(RUN) spikes/s2_hosted_cache.py --mock 2>&1 | tee $(LOGS)/spike2_mock.log

spike3:                ## energy accounting (estimated)
	$(RUN) spikes/s3_m4_energy.py 2>&1 | tee $(LOGS)/spike3.log

phase1: test smoke-mock spike1 spike3 smoke

# ---------------------------------------------------------------- Phase 2
data:                  ## re-download raw corpus from Hugging Face (not needed: data/ is committed)
	$(PYTHON) camir/data/download_and_prep.py 2>&1 | tee $(LOGS)/data.log

phase2-data:           ## noisy twins + group-aware stratified splits + held-out IFEval
	$(PYTHON) scripts/prepare_phase2_data.py 2>&1 | tee $(LOGS)/phase2_data.log

spike4:                ## MoE router access + real 2-step tool loop
	$(RUN) spikes/s4_moe_agent_feasibility.py 2>&1 | tee $(LOGS)/spike4.log

spike6:                ## verifier access (hosted echo log-probs if key; local 7B prefill)
	$(RUN) spikes/s6_verifier_access.py 2>&1 | tee $(LOGS)/spike6.log

PER_DATASET ?= 20
HEAVY_PER_DATASET ?= 8
traces:                ## resumable; safe to stop with Ctrl-C and re-run
	@mkdir -p $(LOGS)
	$(RUN) scripts/collect_traces.py --input data/test_group.jsonl --per-dataset $(PER_DATASET) \
		--heavy-per-dataset $(HEAVY_PER_DATASET) --with-twins 2>&1 | tee -a $(LOGS)/collect_traces.log

replay:                ## E1 table, baselines, frontier plots, verifier AUROC -> results/phase_2/
	$(RUN) scripts/run_phase2.py 2>&1 | tee $(LOGS)/phase2_replay.log

s5:                    ## live re-run of cached prompts vs replay
	$(RUN) scripts/run_s5_fidelity.py --n 30 2>&1 | tee $(LOGS)/s5_fidelity.log

phase2: spike4 spike6 traces replay s5

all: phase1 phase2

# ---------------------------------------------------------------- housekeeping
clean-results:         ## delete generated logs/results/checkpoints (keeps trace DB: it cost compute)
	rm -f $(LOGS)/*.log
	rm -rf results/ checkpoints/phase_1/* checkpoints/phase_2/*

clean:
	rm -rf .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
