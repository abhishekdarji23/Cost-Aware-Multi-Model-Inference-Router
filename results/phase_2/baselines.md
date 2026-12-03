# Phase 2 baselines (replayed)

- Hardware: Apple M4 (10 cores, 16.0GB)
- Tiers replayed: small=mlx-community/Qwen2.5-1.5B-Instruct-4bit, medium=mlx-community/Qwen2.5-7B-Instruct-4bit, large=accounts/fireworks/models/qwen3p8-max
- Prompts traced on every tier: 275 (183 of them noisy twins); scorable: 267
- Energy is ESTIMATED (constant 12.5 W x wall time), not measured, and covers this laptop only: hosted calls add 0 local J (provider energy unknown).
- Hosted (large) tier: TTFT/TPOT not measured (non-streaming API); only end-to-end latency.

| policy | accuracy | usd/query | mean ms | p95 ms | p99 ms | local J/query (est.) | tier mix S/M/L | escalated | wasted time |
|---|---|---|---|---|---|---|---|---|---|
| always-small | 41.2% | 0.000000 | 1063 | 4078 | 6058 | 13.29 | 100/0/0 | 0.0% | 0.0% |
| always-medium | 55.8% | 0.000000 | 5089 | 18774 | 25503 | 63.62 | 0/100/0 | 0.0% | 0.0% |
| always-large | 83.5% | 0.000778 | 1303 | 2623 | 3470 | 0.00 | 0/0/100 | 0.0% | 0.0% |
| random-mix | 60.7% | 0.000245 | 2533 | 11679 | 24052 | 26.56 | 36/31/32 | 0.0% | 0.0% |
| oracle | 84.3% | 0.000197 | 1626 | 5503 | 16095 | 16.55 | 58/19/23 | 0.0% | 0.0% |
| logprob-cascade(mean_logprob>=-0.361) | 53.6% | 0.000125 | 1309 | 4160 | 8388 | 13.29 | 75/0/25 | 25.1% | 9.7% |
| logprob-cascade(mean_logprob>=-0.196) | 65.5% | 0.000307 | 1611 | 4709 | 8388 | 13.29 | 49/0/51 | 50.5% | 25.2% |
| logprob-cascade(mean_logprob>=-0.103) | 79.0% | 0.000579 | 2024 | 6285 | 8707 | 13.29 | 25/0/75 | 75.3% | 42.7% |
| complexity-router (LiteLLM-style, re-impl.) | 55.1% | 0.000238 | 2375 | 9381 | 23100 | 25.24 | 52/31/17 | 0.0% | 0.0% |
| feature-router(p>=0.5) | 68.9% | 0.000565 | 1150 | 2921 | 5611 | 3.78 | 40/0/60 | 0.0% | 0.0% |
