# E1: per-tier, per-source characterization

- Hardware: Apple M4 (10 cores, 16.0GB)
- Tiers replayed: small=mlx-community/Qwen2.5-1.5B-Instruct-4bit, medium=mlx-community/Qwen2.5-7B-Instruct-4bit, large=accounts/fireworks/models/qwen3p8-max
- Prompts traced on every tier: 275 (183 of them noisy twins); scorable: 267
- Energy is ESTIMATED (constant 12.5 W x wall time), not measured, and covers this laptop only: hosted calls add 0 local J (provider energy unknown).
- Hosted (large) tier: TTFT/TPOT not measured (non-streaming API); only end-to-end latency.

| source | tier | n | n_scored | accuracy | acc_clean_only | usd_per_query | ttft_ms | tpot_ms | p50_ms | p95_ms | p99_ms | energy_J_per_query | mean_out_tokens | truncated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arc_easy | small | 62 | 62 | 72.6% | 75.0% | 0.000000 | 196 | 14.9 | 216 | 399 | 432 | 3.03 (est.) | 4 | 6.5% |
| arc_easy | medium | 62 | 62 | 91.9% | 95.0% | 0.000000 | 964 | 60.8 | 1119 | 2105 | 2341 | 15.19 (est.) | 5 | 16.1% |
| arc_easy | large | 62 | 62 | 100.0% | 100.0% | 0.000326 | not measured | not measured | 826 | 1283 | 2227 | none | 16 | 96.8% |
| bigcodebench | small | 29 | 29 | 3.4% | 12.5% | 0.000000 | 338 | 15.1 | 2153 | 4579 | 4914 | 28.46 (est.) | 128 | 0.0% |
| bigcodebench | medium | 29 | 29 | 3.4% | 12.5% | 0.000000 | 1601 | 59.6 | 9941 | 17838 | 23194 | 134.47 (est.) | 154 | 0.0% |
| bigcodebench | large | 29 | 29 | 55.2% | 62.5% | 0.001616 | not measured | not measured | 1918 | 4561 | 6047 | none | 205 | 3.4% |
| gsm8k | small | 32 | 32 | 43.8% | 37.5% | 0.000000 | 272 | 14.7 | 2570 | 4776 | 5873 | 36.36 (est.) | 181 | 9.4% |
| gsm8k | medium | 32 | 32 | 59.4% | 62.5% | 0.000000 | 1228 | 57.6 | 13446 | 23113 | 25951 | 174.30 (est.) | 221 | 12.5% |
| gsm8k | large | 32 | 32 | 100.0% | 100.0% | 0.001171 | not measured | not measured | 1732 | 2466 | 3296 | none | 148 | 0.0% |
| humaneval | small | 20 | 20 | 65.0% | 50.0% | 0.000000 | 356 | 16.3 | 1433 | 2097 | 2833 | 18.84 (est.) | 75 | 0.0% |
| humaneval | medium | 20 | 20 | 90.0% | 87.5% | 0.000000 | 1629 | 62.1 | 5746 | 9053 | 9124 | 72.38 (est.) | 70 | 0.0% |
| humaneval | large | 20 | 20 | 100.0% | 100.0% | 0.001726 | not measured | not measured | 2141 | 2446 | 2651 | none | 225 | 0.0% |
| mmlu | small | 56 | 56 | 41.1% | 40.0% | 0.000000 | 226 | 17.8 | 229 | 432 | 782 | 3.50 (est.) | 3 | 7.1% |
| mmlu | medium | 56 | 56 | 67.9% | 70.0% | 0.000000 | 1271 | 70.6 | 1403 | 2862 | 4469 | 19.80 (est.) | 5 | 25.0% |
| mmlu | large | 56 | 56 | 91.1% | 95.0% | 0.000375 | not measured | not measured | 816 | 1174 | 2051 | none | 16 | 100.0% |
| mmlu_pro | small | 68 | 68 | 20.6% | 35.0% | 0.000000 | 332 | 14.0 | 370 | 654 | 758 | 5.03 (est.) | 6 | 20.6% |
| mmlu_pro | medium | 68 | 68 | 23.5% | 25.0% | 0.000000 | 1847 | 68.4 | 1694 | 3901 | 4895 | 25.25 (est.) | 3 | 13.2% |
| mmlu_pro | large | 68 | 68 | 61.8% | 65.0% | 0.000541 | not measured | not measured | 831 | 1762 | 2760 | none | 16 | 100.0% |
| wildchat | small | 8 | 0 | unscored | - | 0.000000 | 1203 | 23.8 | 5587 | 10190 | 10651 | 70.30 (est.) | 187 | 62.5% |
| wildchat | medium | 8 | 0 | unscored | - | 0.000000 | 5906 | 101.1 | 23329 | 56309 | 62600 | 350.25 (est.) | 217 | 75.0% |
| wildchat | large | 8 | 0 | unscored | - | 0.002120 | not measured | not measured | 2371 | 3342 | 3395 | none | 198 | 62.5% |
| ALL | small | 275 | 267 | 41.2% | 45.2% | 0.000000 | 300 | 15.7 | 372 | 4078 | 6058 | 13.29 (est.) | 48 | 10.9% |
| ALL | medium | 275 | 267 | 55.8% | 60.7% | 0.000000 | 1535 | 64.1 | 1790 | 18774 | 25503 | 63.62 (est.) | 56 | 15.6% |
| ALL | large | 275 | 267 | 83.5% | 86.9% | 0.000778 | not measured | not measured | 899 | 2623 | 3470 | none | 72 | 69.1% |
