# Overnight Inference Report

Created: `2026-07-09T04:45:42`

## Results

| Run | Exit | Metrics | Avg time | Wall time | Real system RAM | Peak process RSS | JSON | CSV | Log |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| task1_full_siglip_fp16_qwen4b_awq_int4 | 0 | F1=0.7149469623915139, precision=0.7905736830880785, recall=0.6525259637387784, rows=6756 | 1.10 s | 2.21 h | 3388.9 MiB | 11449.6 MiB | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task1_full_siglip_fp16_qwen4b_awq_int4.json` | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task1_full_siglip_fp16_qwen4b_awq_int4.csv` | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/logs/task1_full_siglip_fp16_qwen4b_awq_int4.log` |
| task2_full_siglip_fp16_reranker2b_int4 | 0 | caption_acc=0.6925531914893617, class_acc=0.8858156028368794, siglip_top1=0.5960992907801419, rows=2820 | 0.98 s | 46.33 min | 2545.2 MiB | 7191.2 MiB | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task2_full_siglip_fp16_reranker2b_int4.json` | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task2_full_siglip_fp16_reranker2b_int4.csv` | `/home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/logs/task2_full_siglip_fp16_reranker2b_int4.log` |

## RAM Definition

`Real system RAM` is sampled externally as `peak system used during subprocess - system used after subprocess exit`.
`Peak process RSS` is the maximum RSS of the pipeline process tree while it was running.

## Commands

### task1_full_siglip_fp16_qwen4b_awq_int4

```bash
/home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/code/orin_task1_pipeline.py --eval-samples 6756 --eval-first --image-dir /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered --images-list /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt --image-ground-truth-map /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv --siglip-backend tensorrt_engine --siglip-trt-engine /home/danilopau/models_quant/siglip2_visual/visual_fp16.engine --text-cache /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit --vlm-backend edgellm --edgellm-runtime-mode persistent --edgellm-model-name Qwen3-VL-4B-Instruct --edgellm-llm-engine-profile max-input-4096 --vlm-prompt-mode confidence --skip-vlm-rel-gap-threshold 0.25 --checkpoint-every 50 --measure --output-json /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task1_full_siglip_fp16_qwen4b_awq_int4.json --predictions-csv /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task1_full_siglip_fp16_qwen4b_awq_int4.csv
```

### task2_full_siglip_fp16_reranker2b_int4

```bash
/home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/code/orin_task2_pipeline.py --eval-all --image-dir /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/food500_subset/images --manifest /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/dataset/food500_subset/manifest.csv --evaluation-json /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/labels/evaluation_data.json --caption-bank-json /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/labels/evaluation_data.json --caption-text-mode caption --siglip-backend tensorrt_engine --siglip-trt-engine /home/danilopau/models_quant/siglip2_visual/visual_fp16.engine --caption-cache /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz --caption-cache-allow-mismatch --caption-cache-require-hit --final-score-mode siglip_guarded --siglip-keep-gap 3.0 --siglip-top-k 5 --rerank-top-k 5 --reranker-size 2B --reranker-backend edgellm --reranker-edgellm-score-mode logit_score --edgellm-model-name Qwen3-VL-Reranker-2B --edgellm-llm-engine-dir /home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine_in1024/llm --edgellm-visual-engine-dir /home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/visual --edgellm-runtime-mode persistent --measure --measure-ram --ram-sample-interval-ms 500 --output-json /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task2_full_siglip_fp16_reranker2b_int4.json --predictions-csv /home/danilopau/Desktop/andrea_dishcovery_demo/dishcovery/outputs/overnight_inference/20260709_014628/task2_full_siglip_fp16_reranker2b_int4.csv
```
