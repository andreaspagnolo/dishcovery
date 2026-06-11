# Dishcovery Reproducibility Package

## 1. Overview

This repository contains the minimal code and metadata needed to reproduce the
MMFood100K/Dishcovery/Food500Cap experiments described in the thesis:

- Task 1: multi-label ingredient recognition from food images.
- Task 2: image-to-caption retrieval with SigLIP2 recall and Qwen3-VL reranking.
- Jetson Orin measurement scripts for latency, power, and resource summaries.
- Dishcovery Challenge submission-file builder.

## 2. Quickstart

Create an environment and install dependencies:

```bash
cd github_repo
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Jetson Orin, install the NVIDIA/JetPack-compatible PyTorch and torchvision
builds before installing the remaining requirements.

Run a syntax check:

```bash
python -m py_compile code/*.py
```

Run Task 1 on the 350-image benchmark subset:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 350 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt \
  --output-json outputs/task1_orin/food100k_350.json \
  --predictions-csv outputs/task1_orin/food100k_350_predictions.csv
```

Run Task 2 on the Food500-Cap 350-image subset with the guarded 2B reranker:

```bash
python code/orin_task2_pipeline.py \
  --eval-all \
  --images-list dataset/food500_subset/images.txt \
  --caption-text-mode caption \
  --reranker-size 2B \
  --siglip-top-k 5 \
  --rerank-top-k 5 \
  --final-score-mode siglip_guarded \
  --siglip-keep-gap 2.0 \
  --output-json outputs/task2_orin/food500_stage4e_reranker2b_guarded.json \
  --predictions-csv outputs/task2_orin/food500_stage4e_reranker2b_guarded.csv
```

## 3. Repository Structure

```text
github_repo/
|-- code/
|   |-- orin_task1_pipeline.py
|   |-- orin_task2_pipeline.py
|   |-- orin_measurements.py
|   `-- build_dishcovery_submission.py
|-- dataset/
|   |-- MM-Food-100K/
|   |-- dishcovery/Test1/
|   |-- dishcovery/Test2/
|   `-- food500_subset/
|-- labels/
|   |-- MM-Food-100K_image_url_ingredients_cleaned_v1_mapped.json
|   |-- MM-Food-100K_image_url_ingredients_oldcaptions_aligned_qwen5_from_rawcsv_aliasmapped.json
|   `-- evaluation_data.json
|-- requirements.txt
`-- README.md
```

## 4. Data Setup

The actual image files are external and must be restored before running the
pipelines. Place them at these paths:

```text
dataset/MM-Food-100K/images/
dataset/dishcovery/Test1/imgs/
dataset/dishcovery/Test2/imgs/
dataset/food500_subset/images/
```

The committed metadata files are:

| File | Purpose |
| --- | --- |
| `dataset/MM-Food-100K/captions_cleaned.txt` | Cleaned Task 1 ingredient label vocabulary. |
| `dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt` | Food100K aligned Task 1 evaluation list. |
| `dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt` | 350-image Task 1 benchmark subset. |
| `dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv` | Food100K image-to-label row map for cleaned-label experiments. |
| `dataset/MM-Food-100K/image_ground_truth_rows_oldcaptions_aligned_qwen5_from_rawcsv_aliasmapped.csv` | Food100K image-to-label row map for original-caption alignment. |
| `dataset/dishcovery/Test1/captions.txt` | Original uncleaned Dishcovery Task 1 labels. |
| `dataset/dishcovery/Test1/images.txt` | Dishcovery Task 1 test image order. |
| `dataset/dishcovery/Test2/captions.json` | Dishcovery Task 2 candidate caption bank. |
| `dataset/dishcovery/Test2/images.txt` | Dishcovery Task 2 test image order. |
| `dataset/food500_subset/images.txt` | Fixed 350-image Food500-Cap benchmark subset used in the paper. |
| `dataset/food500_subset/manifest.csv` | Food500-Cap metadata used by Task 2 evaluation. |
| `labels/evaluation_data.json` | Food500-Cap evaluation captions. |

Generated embeddings and reports are not committed. They are recreated under
`outputs/cache/` and `outputs/...` when scripts run.

## 5. Task 1 Reproduction

The Task 1 pipeline uses SigLIP2 for image-to-label recall and Qwen3-VL for
closed-choice visual scoring.

Full aligned Food100K evaluation:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 6756 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt \
  --image-ground-truth-map dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv \
  --output-json outputs/task1_orin/food100k_full_aligned.json \
  --predictions-csv outputs/task1_orin/food100k_full_aligned_predictions.csv
```

Resource-aware run with the skip-VLM policy:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 350 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt \
  --skip-vlm-rel-gap-threshold 0.25 \
  --measure \
  --output-json outputs/task1_orin/food100k_350_skip_vlm.json \
  --predictions-csv outputs/task1_orin/food100k_350_skip_vlm_predictions.csv
```

Dishcovery Task 1 test inference:

```bash
python code/orin_task1_pipeline.py \
  --inference-only \
  --eval-samples 6756 \
  --eval-first \
  --image-dir dataset/dishcovery/Test1/imgs \
  --images-list dataset/dishcovery/Test1/images.txt \
  --captions dataset/dishcovery/Test1/captions.txt \
  --text-cache outputs/cache/orin_siglip2_dishcovery_test1_text_feats_cache.npz \
  --output-json outputs/task1_orin/dishcovery_test1.json \
  --predictions-csv outputs/task1_orin/dishcovery_test1_predictions.csv
```

The inference-only CSV contains `row_id` and `class_ids`, so it can be passed
directly to `code/build_dishcovery_submission.py`.

## 6. Task 2 Reproduction

Task 2 first recalls candidate captions with SigLIP2, then reranks image-caption
pairs with Qwen3-VL.

Food500-Cap Stage 4, 8B reranker:

```bash
python code/orin_task2_pipeline.py \
  --eval-all \
  --images-list dataset/food500_subset/images.txt \
  --caption-text-mode caption \
  --reranker-size 8B \
  --siglip-top-k 5 \
  --rerank-top-k 5 \
  --final-score-mode rerank \
  --output-json outputs/task2_orin/food500_stage4_reranker8b.json \
  --predictions-csv outputs/task2_orin/food500_stage4_reranker8b.csv
```

Food500-Cap Stage 4-E, guarded 2B reranker:

```bash
python code/orin_task2_pipeline.py \
  --eval-all \
  --images-list dataset/food500_subset/images.txt \
  --caption-text-mode caption \
  --reranker-size 2B \
  --siglip-top-k 5 \
  --rerank-top-k 5 \
  --final-score-mode siglip_guarded \
  --siglip-keep-gap 2.0 \
  --output-json outputs/task2_orin/food500_stage4e_reranker2b_guarded.json \
  --predictions-csv outputs/task2_orin/food500_stage4e_reranker2b_guarded.csv
```

Dishcovery Task 2 test inference:

```bash
python code/orin_task2_pipeline.py \
  --inference-only \
  --measure \
  --eval-all \
  --image-dir dataset/dishcovery/Test2/imgs \
  --images-list dataset/dishcovery/Test2/images.txt \
  --caption-bank-json dataset/dishcovery/Test2/captions.json \
  --caption-cache outputs/cache/orin_task2_siglip2_dishcovery_caption_bank_cache.npz \
  --reranker-size 2B \
  --siglip-top-k 5 \
  --rerank-top-k 5 \
  --final-score-mode siglip_guarded \
  --siglip-keep-gap 3.0 \
  --output-json outputs/task2_orin/dishcovery_test2_stage4e.json \
  --predictions-csv outputs/task2_orin/dishcovery_test2_stage4e_predictions.csv
```

The Task 2 inference CSV stores the selected caption as `prediction_filename`
with values like `caption_001713`; the submission builder converts this to the
integer class id.

## 7. Measurements

Run the Orin latency and power suite:

```bash
python code/orin_measurements.py suite \
  --tasks task1,task2 \
  --w-configs 15W,30W,50W \
  --output-dir outputs/orin_measurements
```

Run shorter resource measurements:

```bash
python code/orin_measurements.py resources \
  --samples 10 \
  --w-config 30W \
  --output-dir outputs/orin_resource_measurements
```

If you want the scripts to change Jetson power modes automatically, pass
`--set-nvpmodel` and provide `--nvpmodel-modes`, for example
`15W:1,30W:2,50W:0`.

## 8. Build the Dishcovery Submission File

First generate:

- `outputs/task1_orin/dishcovery_test1_predictions.csv`
- `outputs/task2_orin/dishcovery_test2_stage4e_predictions.csv`

Then run:

```bash
python code/build_dishcovery_submission.py \
  --task1-predictions outputs/task1_orin/dishcovery_test1_predictions.csv \
  --task2-predictions outputs/task2_orin/dishcovery_test2_stage4e_predictions.csv \
  --output outputs/dishcovery_stage4e_submission.csv
```

The output path is under `outputs/`, so it is ignored by git. Do not commit a
generated `submission.csv`.

## 9. Clean Repository Policy

Committed files are limited to code and metadata needed for reproduction. The
following are deliberately excluded:

- actual image folders
- model checkpoints and Hugging Face caches
- generated embeddings
- generated reports and prediction CSV files
- generated challenge submission files
- demo application code

This keeps the repository small while preserving the commands needed to
regenerate the experimental outputs.
