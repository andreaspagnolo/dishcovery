# Task 2 Candidate List Sweep

Final score mode: `siglip_guarded` with `--siglip-keep-gap 3.0`.
Reranker: size `2B`, dtype `float16`.
Caption bank: `None`.

| Run | Rows | Caption bank | Candidates avg/min/max | Caption P/R/F1 | Caption accuracy | Class P/R/F1 | Class accuracy | Truth in candidates | Qwen pairs | Guard skips | Avg time/instance | P95 time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_top3 | 350 | 4940 | 3.0/3/3 | 0.665714/0.665714/0.665714 | 0.665714 | 0.897143/0.897143/0.897143 | 0.897143 | 0.765714 | 810 | 80 | 1.421s | 3.502s |
| fixed_top5 | 350 | 4940 | 5.0/5/5 | 0.711429/0.711429/0.711429 | 0.711429 | 0.905714/0.905714/0.905714 | 0.905714 | 0.865714 | 1350 | 80 | 2.103s | 5.359s |
| fixed_top7 | 350 | 4940 | 7.0/7/7 | 0.717143/0.717143/0.717143 | 0.717143 | 0.902857/0.902857/0.902857 | 0.902857 | 0.914286 | 1890 | 80 | 2.794s | 7.282s |
| fixed_top10 | 350 | 4940 | 10.0/10/10 | 0.711429/0.711429/0.711429 | 0.711429 | 0.897143/0.897143/0.897143 | 0.897143 | 0.954286 | 2700 | 80 | 3.885s | 10.318s |
| dynamic | 350 | 4940 | 29.0/12/150 | 0.697143/0.697143/0.697143 | 0.697143 | 0.857143/0.857143/0.857143 | 0.857143 | 0.985714 | 8921 | 80 | 11.916s | 45.017s |

Caption and class F1 are micro-F1 scores for this single-label top-1 task, so they match the corresponding top-1 accuracy.
Detailed JSON report: `reports/task2_candidate_sweep_original350_all_fullbank.json`
