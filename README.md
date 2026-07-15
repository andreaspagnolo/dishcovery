# Food Image Understanding on Jetson Orin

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

## 3. Repository Structure

```text
github_repo/
|-- code/
|   |-- edgellm_qwen.py
|   |-- quantization/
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
|-- reports/
|   `-- quantized_qwen/
|-- requirements.txt
`-- README.md
```

## 4. Data Setup and External Resources

The actual image files are external and must be downloaded or restored before
running the pipelines. This repository only commits the code, label files,
image lists, and metadata needed to reproduce the experiments.

The pipelines expect the local image folders to be available at:

```text
dataset/MM-Food-100K/images/
dataset/dishcovery/Test1/imgs/
dataset/dishcovery/Test2/imgs/
dataset/food500_subset/images/
```

### 4.1 MM-Food-100K

MM-Food-100K is used for the Task 1 ingredient-recognition experiments. The
Hugging Face dataset repository is `Codatta/MM-Food-100K`.

Install or update `huggingface_hub`, then download the dataset snapshot:

```bash
python -m pip install -U huggingface_hub
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Codatta/MM-Food-100K",
    repo_type="dataset",
    local_dir="dataset/MM-Food-100K/raw",
    max_workers=50,
)
PY
```

`repo_type="dataset"` is required because `snapshot_download` otherwise treats
the repository as a model repository by default.

The pipeline expects local image files under:

```text
dataset/MM-Food-100K/images/
```

If the downloaded Hugging Face snapshot contains metadata with image URLs rather
than already-materialized image files, download the referenced images and place
them in `dataset/MM-Food-100K/images/` using the same filenames expected by the
image-list files below.

Required committed metadata for MM-Food-100K:

| File | Purpose |
| --- | --- |
| `dataset/MM-Food-100K/captions_cleaned.txt` | Cleaned Task 1 ingredient label vocabulary. |
| `dataset/MM-Food-100K/images.txt` | 14,119-row Food100K image list used by the full quantized Qwen3-VL/EdgeLLM run. |
| `dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt` | Food100K aligned Task 1 evaluation list. |
| `dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt` | 350-image Task 1 benchmark subset. |
| `dataset/MM-Food-100K/image_ground_truth_rows.csv` | Food100K image-to-label row map for the 14,119-row full quantized Qwen3-VL/EdgeLLM run. |
| `dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv` | Food100K image-to-label row map for cleaned-label experiments. |
| `dataset/MM-Food-100K/image_ground_truth_rows_oldcaptions_aligned_qwen5_from_rawcsv_aliasmapped.csv` | Food100K image-to-label row map for original-caption alignment. |

### 4.2 Food500-Cap / ISIA Food-500 images

Food500-Cap is used for the Task 2 image-to-caption retrieval experiments. The
caption metadata used by this repository is committed in `labels/evaluation_data.json`,
while the corresponding images come from the ISIA Food-500 dataset.

Download the ISIA Food-500 images from the official dataset page:

```text
http://123.57.42.89/FoodComputing-Dataset/ISIA-Food500.html
```

After downloading and extracting the dataset, copy or symlink the Food500-Cap
subset images used by this repository into:

```text
dataset/food500_subset/images/
```

The subset image order and metadata are defined by:

| File | Purpose |
| --- | --- |
| `dataset/food500_subset/images.txt` | Fixed 350-image Food500-Cap benchmark subset used in the paper. |
| `dataset/food500_subset/manifest.csv` | Food500-Cap metadata used by Task 2 evaluation. |
| `labels/evaluation_data.json` | Food500-Cap evaluation captions. |

Verify that the local image folder matches the expected image list:

```bash
head dataset/food500_subset/images.txt
ls dataset/food500_subset/images/ | head
```

### 4.3 Dishcovery Challenge dataset

Dishcovery test data is required for challenge inference and for building the
final submission file. Download it from the Kaggle competition data page:

```text
https://www.kaggle.com/competitions/dishcovery-mission-ii-cvpr-2026/data
```

In the Kaggle web interface, open the **Data** tab and use the **Download All**
button at the bottom of the page. You may need to sign in to Kaggle and accept
the competition rules before downloading.

Alternatively, after configuring your Kaggle API credentials, you can download
from the command line:

```bash
python -m pip install -U kaggle
mkdir -p dataset/dishcovery/raw
kaggle competitions download \
  -c dishcovery-mission-ii-cvpr-2026 \
  -p dataset/dishcovery/raw
unzip dataset/dishcovery/raw/dishcovery-mission-ii-cvpr-2026.zip \
  -d dataset/dishcovery/raw
```

After extraction, place the Dishcovery image folders at:

```text
dataset/dishcovery/Test1/imgs/
dataset/dishcovery/Test2/imgs/
```

The committed Dishcovery metadata files are:

| File | Purpose |
| --- | --- |
| `dataset/dishcovery/Test1/captions.txt` | Original uncleaned Dishcovery Task 1 labels. |
| `dataset/dishcovery/Test1/images.txt` | Dishcovery Task 1 test image order. |
| `dataset/dishcovery/Test2/captions.json` | Dishcovery Task 2 candidate caption bank. |
| `dataset/dishcovery/Test2/images.txt` | Dishcovery Task 2 test image order. |

### 4.4 Expected final data layout

After downloading all external resources, the dataset folder should look like
this:

```text
dataset/
|-- MM-Food-100K/
|   |-- raw/
|   |-- images/
|   |-- captions_cleaned.txt
|   |-- images.txt
|   |-- images_dishcovery_aligned_qwen3_counts.txt
|   |-- images_significant_subset_qwen3_350.txt
|   |-- image_ground_truth_rows.csv
|   |-- image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv
|   `-- image_ground_truth_rows_oldcaptions_aligned_qwen5_from_rawcsv_aliasmapped.csv
|-- dishcovery/
|   |-- raw/
|   |-- Test1/
|   |   |-- imgs/
|   |   |-- captions.txt
|   |   `-- images.txt
|   `-- Test2/
|       |-- imgs/
|       |-- captions.json
|       `-- images.txt
`-- food500_subset/
    |-- images/
    |-- images.txt
    `-- manifest.csv
```

Generated embeddings and routine run outputs are recreated under `outputs/cache/`
and `outputs/...` when scripts run. Do not commit downloaded image folders,
Hugging Face snapshots, generated embeddings, routine prediction CSVs, or
challenge submission files. This branch intentionally commits only the curated
quantized-Qwen comparison artifacts under `reports/quantized_qwen/`.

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

### 5.1 Quantized/Optimized Qwen3-VL With TensorRT EdgeLLM

This branch adds an optional TensorRT EdgeLLM backend for the Task 1 Qwen3-VL
scorer. The default backend is still Transformers; use `--vlm-backend edgellm`
to select the optimized engine.

The EdgeLLM helper expects, by default:

```text
../TensorRT-Edge-LLM/
/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-4B-Instruct/engines/llm/
/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-4B-Instruct/engines/visual/
```

Override these paths with `--edgellm-root`, `--edgellm-workspace`,
`--edgellm-llm-engine-dir`, and `--edgellm-visual-engine-dir` if your engines
are elsewhere.

Optimized persistent EdgeLLM run, fixed top-20 candidates:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 350 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt \
  --vlm-backend edgellm \
  --edgellm-model-name Qwen3-VL-4B-Instruct \
  --edgellm-runtime-mode persistent \
  --edgellm-timeout-sec 300 \
  --edgellm-startup-timeout-sec 300 \
  --vlm-max-new-tokens 48 \
  --skip-vlm-rel-gap-threshold 0.25 \
  --measure \
  --measure-power \
  --w-config 50W \
  --output-json outputs/task1_orin/edgellm_qwen3vl4b_persistent_skipvlm.json \
  --predictions-csv outputs/task1_orin/edgellm_qwen3vl4b_persistent_skipvlm_predictions.csv
```

Larger-input EdgeLLM run with dynamic candidate lists:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 350 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt \
  --vlm-backend edgellm \
  --edgellm-model-name Qwen3-VL-4B-Instruct \
  --edgellm-runtime-mode persistent \
  --edgellm-llm-engine-profile max-input-4096 \
  --edgellm-timeout-sec 300 \
  --edgellm-startup-timeout-sec 300 \
  --candidate-list-mode dynamic_relative_delta \
  --dynamic-candidate-relative-delta 0.5 \
  --dynamic-candidate-min-k 12 \
  --dynamic-candidate-max-k 150 \
  --vlm-max-new-tokens 48 \
  --skip-vlm-rel-gap-threshold 0.25 \
  --measure \
  --measure-power \
  --w-config 50W \
  --output-json outputs/task1_orin/edgellm_qwen3vl4b_kv4096_350.json \
  --predictions-csv outputs/task1_orin/edgellm_qwen3vl4b_kv4096_350_predictions.csv
```

Full 14,119-row persistent EdgeLLM run summarized in the committed report:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 14119 \
  --eval-first \
  --images-list dataset/MM-Food-100K/images.txt \
  --image-ground-truth-map dataset/MM-Food-100K/image_ground_truth_rows.csv \
  --vlm-backend edgellm \
  --edgellm-model-name Qwen3-VL-4B-Instruct \
  --edgellm-runtime-mode persistent \
  --edgellm-timeout-sec 300 \
  --edgellm-startup-timeout-sec 300 \
  --vlm-max-new-tokens 48 \
  --skip-vlm-rel-gap-threshold 0.25 \
  --measure \
  --measure-power \
  --w-config 50W \
  --output-json outputs/task1_orin/edgellm_qwen3vl4b_persistent_full.json \
  --predictions-csv outputs/task1_orin/edgellm_qwen3vl4b_persistent_full_predictions.csv
```

Curated quantized-Qwen results are committed under `reports/quantized_qwen/`.
The detailed full-dataset comparison is:

```text
reports/quantized_qwen/task1_qwen3vl_full_persistent/qwen3vl_default_vs_edgellm_full_dataset_report.md
```

Selected 350-image results:

| Run | F1 | Avg latency | P95 latency | Energy/image |
| --- | ---: | ---: | ---: | ---: |
| Transformers Qwen3-VL-4B, fixed top-20 | 0.680950 | 1.985 s | 4.290 s | 27.509 J |
| EdgeLLM Qwen3-VL-4B, fixed top-20 | 0.672150 | 0.913 s | 1.772 s | 16.208 J |
| EdgeLLM Qwen3-VL-4B, max-input-4096 dynamic candidates | 0.686275 | 1.010 s | 2.120 s | 18.360 J |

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

### 5.2 SigLIP2 and Qwen3-VL Reranker Quantization Attempts

This branch also adds reproducible helpers for the two remaining model
components:

```text
code/quantization/build_siglip2_visual_engines.py
code/quantization/try_reranker_edgellm_quantization.py
```

Generated model artifacts are intentionally stored outside the git repository:

```text
/home/danilopau/models_quant/siglip2_visual/
/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/
```

SigLIP2 visual encoder result on the Jetson Orin:

| Artifact | Status |
| --- | --- |
| `visual_fp16.engine` | Built successfully with TensorRT FP16. |
| `bench_visual_fp16.log` | Mean batch-1 latency: 143.474 ms, throughput: 6.976 qps on random input. |
| `visual_int8_matmul_qdq_8calib_minmax.engine` | Built successfully from calibrated MatMul-only INT8 QDQ ONNX with FP16 fallback. |
| `bench_visual_int8_matmul_qdq_8calib_minmax.log` | Mean batch-1 latency: 112.126 ms, throughput: 8.884 qps on random input. |
| `visual_int8_mixed_qdq_8calib_minmax.onnx` | Generated with Conv+MatMul QDQ, but TensorRT rejected the Conv bias `DequantizeLinear` pattern. |
| `visual_int4_ffn_qdq.onnx` | Generated, but TensorRT rejected symmetric QDQ scales. |
| `visual_int4_ffn_asym_qdq.onnx` | Generated, but TensorRT rejected the INT4 initializer import. |
| `visual_int4_*.engine` | Not built. Use the FP16 TensorRT engine or the PyTorch/ONNX fallback. |

Run or reproduce the SigLIP2 build:

```bash
/home/danilopau/models_quant/onnx_tools_env/bin/python \
  code/quantization/build_siglip2_visual_engines.py \
  --siglip-onnx /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/models/onnx/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx \
  --output-dir /home/danilopau/models_quant/siglip2_visual \
  --trtexec /usr/src/tensorrt/bin/trtexec
```

Run only the successful INT8 MatMul QDQ experiment:

```bash
/home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python \
  code/quantization/build_siglip2_visual_engines.py \
  --siglip-onnx /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/models/onnx/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx \
  --output-dir /home/danilopau/models_quant/siglip2_visual \
  --trtexec /usr/src/tensorrt/bin/trtexec \
  --skip-fp16 \
  --skip-int4 \
  --build-int8-qdq \
  --int8-calibration-images 8 \
  --int8-calibration-method minmax \
  --int8-op-types MatMul
```

The INT8 result above is a buildability/latency artifact calibrated with only
8 images. Validate task-level SigLIP candidate recall before using it as a paper
result.

The Task 1 and Task 2 pipelines now expose a SigLIP backend switch:

```bash
--siglip-backend pytorch      # default and safest
--siglip-backend onnxruntime
--siglip-backend tensorrt
--siglip-onnx-dir /path/to/ViT-gopt-16-SigLIP2-384-ONNX
--siglip-trt-cache-dir /path/to/trt_cache
```

The `tensorrt` backend uses ONNX Runtime TensorRT EP if that provider is
available in the Python environment. The separately built `visual_fp16.engine`
is recorded as a deployable TensorRT artifact, but the pipeline remains on the
safe PyTorch backend by default.

Qwen3-VL-Reranker-2B EdgeLLM result on the Jetson Orin:

| Artifact | Status |
| --- | --- |
| `quantized_int4_awq/` | Created successfully. |
| `onnx/llm/` and `onnx/visual/` | Exported successfully. |
| `engine/llm/llm.engine` | Built successfully, 780 MB. |
| `engine/visual/visual/visual.engine` | Built successfully, 789 MB. |
| `engine/llm/external_int4_ffn_weights.safetensors` | Built successfully, 520 MB. |

Run or reproduce the reranker build:

```bash
/home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python \
  code/quantization/try_reranker_edgellm_quantization.py \
  --edge-llm-repo /home/danilopau/Desktop/andrea_dishcovery_demo/TensorRT-Edge-LLM \
  --workspace-dir /home/danilopau/tensorrt-edgellm-workspace \
  --model-id Qwen/Qwen3-VL-Reranker-2B \
  --model-name Qwen3-VL-Reranker-2B \
  --skip-download \
  --python /home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python
```

The summary file is:

```text
/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/edgellm_quantization_summary.json
```

Do not replace the Task 2 PyTorch/Transformers reranker with the TensorRT
reranker engines until the reranker scoring semantics are validated on the same
image-caption pairs used by the paper.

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
