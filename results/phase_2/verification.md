# Verification traces: 7B prefill verifier scoring the 1.5B answer

For every traced prompt the medium tier (Qwen2.5-7B, 4-bit) scored the small tier's answer in one teacher-forced prefill pass (no decoding). AUROC = probability that a correct small answer gets a higher score than a wrong one (0.5 = no signal).

Scorable prompts with a verification trace: 267

| source | n | small_acc | AUROC verifier mean_lp | AUROC small self mean_lp | verify time ms (mean) | 7B generate time ms (mean) | verify J (est.) |
|---|---|---|---|---|---|---|---|
| arc_easy | 62 | 72.6% | 0.915 | 0.775 | 972 | 1215 | 12.15 |
| bigcodebench | 29 | 3.4% | 0.857 | 0.571 | 2742 | 10758 | 34.28 |
| gsm8k | 32 | 43.8% | 0.591 | 0.587 | 2705 | 13944 | 33.82 |
| humaneval | 20 | 65.0% | 1.000 | 0.923 | 2183 | 5791 | 27.29 |
| mmlu | 56 | 41.1% | 0.968 | 0.660 | 1313 | 1584 | 16.41 |
| mmlu_pro | 68 | 20.6% | 0.840 | 0.837 | 2019 | 2020 | 25.23 |
| ALL | 267 | 41.2% | 0.818 | 0.755 | 1801 | 4402 | 22.51 |

Reading: the verifier is useful for P5 (Phase 3) only where its AUROC is clearly above 0.5 AND one verification pass is much cheaper than generating with the bigger model. For one-token multiple-choice answers, a prefill pass costs about as much as 7B generation, so the saving can only come from long-answer sources (math, code).
