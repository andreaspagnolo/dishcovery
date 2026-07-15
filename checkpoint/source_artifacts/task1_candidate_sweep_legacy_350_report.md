# Task 1 Candidate List Sweep

Images list: `/home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/images_full_difficulty_subset_qwen3_350.txt`
Default Task1 logic: `current`. Individual run rows may override it.
Skip VLM: rel-gap >= `0.25`, selector `top_ratio`, max labels `3`.
Prompt mode: `confidence`.
Extra Task 1 args: `--siglip-backend tensorrt_engine --siglip-trt-engine /home/danilopau/models_quant/siglip2_visual/visual_fp16.engine --text-cache outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit --vlm-backend edgellm --edgellm-runtime-mode persistent --edgellm-model-name Qwen3-VL-4B-Instruct --edgellm-llm-engine-profile max-input-4096`.

| Run | Logic | Candidate Mode | Rows | Candidates avg/min/p95/max | F1 | Precision | Recall | Row Avg F1 | Exact | Mean Pred | Skip Rate | Avg Time | Avg Qwen | P95 Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_fixed_top10 | legacy_siglip_qwen | fixed_topk | 350 | 10.0/10/10.0/10 | 0.742812 | 0.742812 | 0.742812 | 0.823971 | 225/350 | 1.789 | 0.4714 | 0.868s | 0.600s | 1.958s |
| legacy_fixed_top15 | legacy_siglip_qwen | fixed_topk | 350 | 15.0/15/15.0/15 | 0.757282 | 0.767213 | 0.747604 | 0.832097 | 229/350 | 1.743 | 0.4714 | 0.925s | 0.656s | 2.032s |
| legacy_fixed_top20 | legacy_siglip_qwen | fixed_topk | 350 | 20.0/20/20.0/20 | 0.757877 | 0.787931 | 0.730032 | 0.830800 | 234/350 | 1.657 | 0.4714 | 0.978s | 0.711s | 2.359s |
| legacy_fixed_top25 | legacy_siglip_qwen | fixed_topk | 350 | 25.0/25/25.0/25 | 0.747710 | 0.780870 | 0.717252 | 0.825102 | 229/350 | 1.643 | 0.4714 | 1.077s | 0.809s | 3.261s |
| legacy_fixed_top30 | legacy_siglip_qwen | fixed_topk | 350 | 30.0/30/30.0/30 | 0.745964 | 0.796733 | 0.701278 | 0.824776 | 233/350 | 1.574 | 0.4714 | 1.244s | 0.961s | 3.900s |
| legacy_dynamic | legacy_siglip_qwen | dynamic_relative_delta | 350 | 13.2/10/33.6/50 | 0.741235 | 0.776224 | 0.709265 | 0.816760 | 228/350 | 1.634 | 0.4714 | 0.998s | 0.728s | 2.706s |
| legacy_siglip_qwen | legacy_siglip_qwen | legacy_siglip_qwen | 350 | 12.9/8/22.0/22 | 0.747755 | 0.764608 | 0.731629 | 0.826166 | 231/350 | 1.711 | 0.4714 | 0.978s | 0.710s | 2.385s |
