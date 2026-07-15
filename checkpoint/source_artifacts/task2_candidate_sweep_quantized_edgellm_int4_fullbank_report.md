# Task 2 Candidate List Sweep

Final score mode: `siglip_guarded` with `--siglip-keep-gap 3.0`.
Reranker: size `2B`, dtype `float16`.
Caption bank: `labels/evaluation_data.json`.
Extra Task 2 args: `--siglip-backend tensorrt_engine --siglip-trt-engine /home/danilopau/models_quant/siglip2_visual/visual_fp16.engine --caption-cache-allow-mismatch --caption-cache-require-hit --reranker-backend edgellm --reranker-edgellm-score-mode logit_score --edgellm-model-name Qwen3-VL-Reranker-2B --edgellm-llm-engine-dir /home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine_in1024/llm --edgellm-visual-engine-dir /home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/visual --edgellm-runtime-mode persistent --measure-ram --ram-sample-interval-ms 500`.

| Run | Rows | Caption bank | Candidates avg/min/max | Caption P/R/F1 | Caption accuracy | Class P/R/F1 | Class accuracy | Truth in candidates | Qwen pairs | Guard skips | Avg time/instance | P95 time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_top3 | 350 | 4940 | 3.0/3/3 | 0.665714/0.665714/0.665714 | 0.665714 | 0.882857/0.882857/0.882857 | 0.882857 | 0.802857 | 783 | 89 | 0.691s | 1.334s |
| fixed_top5 | 350 | 4940 | 5.0/5/5 | 0.671429/0.671429/0.671429 | 0.671429 | 0.874286/0.874286/0.874286 | 0.874286 | 0.868571 | 1305 | 89 | 1.052s | 2.111s |
| fixed_top7 | 350 | 4940 | 7.0/7/7 | 0.688571/0.688571/0.688571 | 0.688571 | 0.882857/0.882857/0.882857 | 0.882857 | 0.928571 | 1827 | 89 | 1.388s | 2.871s |
| fixed_top10 | 350 | 4940 | 10.0/10/10 | 0.680000/0.680000/0.680000 | 0.680000 | 0.862857/0.862857/0.862857 | 0.862857 | 0.951429 | 2610 | 89 | 1.937s | 3.984s |
| dynamic | 350 | 4940 | 6.8/3/15 | 0.691429/0.691429/0.691429 | 0.691429 | 0.862857/0.862857/0.862857 | 0.862857 | 0.937143 | 2121 | 89 | 1.565s | 4.415s |

Caption and class F1 are micro-F1 scores for this single-label top-1 task, so they match the corresponding top-1 accuracy.
Detailed JSON report: `reports/task2_candidate_sweep_quantized_edgellm_int4_fullbank_report.json`
