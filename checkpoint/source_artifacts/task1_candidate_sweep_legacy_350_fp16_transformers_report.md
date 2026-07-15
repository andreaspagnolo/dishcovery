# Task 1 Candidate List Sweep

Images list: `/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/images_full_difficulty_subset_qwen3_350.txt`
Default Task1 logic: `current`. Individual run rows may override it.
Skip VLM: rel-gap >= `0.25`, selector `top_ratio`, max labels `3`.
Prompt mode: `confidence`.
Extra Task 1 args: `--vlm-backend transformers --vlm-model Qwen/Qwen3-VL-4B-Instruct --siglip-backend pytorch --torch-dtype float16 --text-cache outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit`.

| Run | Logic | Candidate Mode | Rows | Candidates avg/min/p95/max | F1 | Precision | Recall | Row Avg F1 | Exact | Mean Pred | Skip Rate | Avg Time | Avg Qwen | P95 Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_fixed_top10 | legacy_siglip_qwen | fixed_topk | 350 | 10.0/10/10.0/10 | 0.739903 | 0.748366 | 0.731629 | 0.824319 | 228/350 | 1.749 | 0.4886 | 1.876s | 1.495s | 4.924s |
| legacy_fixed_top15 | legacy_siglip_qwen | fixed_topk | 350 | 15.0/15/15.0/15 | 0.743134 | 0.751634 | 0.734824 | 0.826176 | 229/350 | 1.749 | 0.4886 | 2.044s | 1.690s | 7.158s |
| legacy_fixed_top20 | legacy_siglip_qwen | fixed_topk | 350 | 20.0/20/20.0/20 | 0.746929 | 0.766387 | 0.728435 | 0.825684 | 229/350 | 1.700 | 0.4886 | 2.206s | 1.858s | 9.616s |
| legacy_fixed_top25 | legacy_siglip_qwen | fixed_topk | 350 | 25.0/25/25.0/25 | 0.749795 | 0.770658 | 0.730032 | 0.827590 | 229/350 | 1.694 | 0.4886 | 2.397s | 2.051s | 11.997s |
| legacy_fixed_top30 | legacy_siglip_qwen | fixed_topk | 350 | 30.0/30/30.0/30 | 0.742574 | 0.767918 | 0.718850 | 0.824670 | 227/350 | 1.674 | 0.4886 | 2.540s | 2.202s | 14.200s |
| legacy_dynamic | legacy_siglip_qwen | dynamic_relative_delta | 350 | 13.1/10/32.1/50 | 0.740313 | 0.764906 | 0.717252 | 0.819397 | 226/350 | 1.677 | 0.4886 | 2.227s | 1.891s | 6.336s |
| legacy_siglip_qwen | legacy_siglip_qwen | legacy_siglip_qwen | 350 | 12.9/8/22.0/22 | 0.743694 | 0.757877 | 0.730032 | 0.822167 | 228/350 | 1.723 | 0.4886 | 2.121s | 1.771s | 6.680s |
