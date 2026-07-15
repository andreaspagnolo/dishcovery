# Reproducing the Quantized-Qwen Rebuttal Results

This directory is the self-contained result checkpoint for the
`quantized-qwen-results` branch. It contains the result summary, raw evaluation
JSON/CSV/log files, model-feature caches, build metadata, and the exact image
manifests. Image binaries and multi-gigabyte model/engine files are deliberately
not committed.

The numerical summary is [`rebuttal_result.md`](rebuttal_result.md). The ZIP
archive `rebuttal_results_reports.zip` contains this README, the summary, and
all files under `source_artifacts/`.

## 1. Hardware and software

The reported measurements were produced on:

- NVIDIA Jetson AGX Orin, 64 GB unified memory
- Jetson power mode `MODE_50W` (`nvpmodel` mode 3)
- Linux `5.15.185-tegra`, AArch64
- Python 3.10.20
- package versions pinned in the repository `requirements.txt`
- TensorRT-Edge-LLM commit `f9cc74623d95d7acf1addab6026b9d410ba81f52`

Install the Python environment as described in the repository root README.
JetPack-compatible CUDA, TensorRT, PyTorch, and torchvision builds must be used
on Orin.

Clone and build TensorRT-Edge-LLM at the recorded commit, then apply the patch
needed for persistent reranker token-logit scoring:

```bash
git clone https://github.com/NVIDIA/TensorRT-Edge-LLM.git ../TensorRT-Edge-LLM
git -C ../TensorRT-Edge-LLM checkout f9cc74623d95d7acf1addab6026b9d410ba81f52
cp patches/llm_persistent_server.cpp ../TensorRT-Edge-LLM/examples/llm/
git -C ../TensorRT-Edge-LLM apply ../dishcovery/patches/tensorrt_edgellm_reranker_logits.patch
```

Build TensorRT-Edge-LLM following its upstream build instructions. The patched
`llm_persistent_server` binary and `libNvInfer_edgellm_plugin.so` must be present
under `../TensorRT-Edge-LLM/build/`.

## 2. Images and manifests

Images are the only dataset payload excluded from this branch. Restore the
images under any local folders and pass those folders through `--image-dir`.
The exact committed image lists are:

| Experiment | Manifest | Rows | SHA-256 |
| --- | --- | ---: | --- |
| Task1 full | `dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt` | 6756 | `a5b9aa79e21b91bc7249abb4ba0a83c4135295125a2b1ab81b006f71e26f21d3` |
| Task1 350 subset | `dataset/350subset/task1/images.txt` | 350 | `ebbdde7f4b54b16c3d1d2cacef7eb06642617a4f46fffa26925a5e2ec2342f47` |
| Task2 350 subset | `dataset/350subset/task2/images.txt` | 350 | `766216ee10334898a8fd6a2af1635eb8de37efc53b09a8b6784d263eee98ca3d` |
| Task2 full | `dataset/food500_subset/manifest.csv` | 2892 data rows | `c26c5e7a5e771285eed02773866d0fa5815fd09bb6baea605e8ca50970d91464` |

The Task1 ablation subset is **not**
`dataset/MM-Food-100K/images_significant_subset_qwen3_350.txt`. That older list
has a different SHA-256 and produces a different benchmark.

Expected image path forms are:

```text
Task1: <TASK1_IMAGE_DIR>/img_000011.jpg
Task2: <TASK2_IMAGE_DIR>/Abalone/Abalone_0091.jpg
```

The label vocabularies, ground-truth maps, Food500 caption bank, and Task2
manifest are committed under `dataset/` and `labels/`.

## 3. Models and generated engines

The model sources are:

- SigLIP2: `timm/ViT-gopt-16-SigLIP2-384`
- Task1 VLM: `Qwen/Qwen3-VL-4B-Instruct`
- Task2 reranker: `Qwen/Qwen3-VL-Reranker-2B`

The reported quantized configurations use a TensorRT FP16 SigLIP2 visual
engine. Qwen3-VL-4B and Qwen3-VL-Reranker-2B use EdgeLLM INT4 AWQ LLM engines;
their visual encoders remain TensorRT FP16. Thus “INT4” describes the Qwen LLM
weights, not every operation in the complete pipeline.

Build SigLIP2 with:

```bash
python code/quantization/build_siglip2_visual_engines.py \
  --siglip-onnx /path/to/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx \
  --output-dir /path/to/models_quant/siglip2_visual \
  --trtexec /usr/src/tensorrt/bin/trtexec
```

Build the reranker engine with the exact profile used by the checkpoint:

```bash
python code/quantization/try_reranker_edgellm_quantization.py \
  --edge-llm-repo /path/to/TensorRT-Edge-LLM \
  --workspace-dir /path/to/tensorrt-edgellm-workspace \
  --model-id Qwen/Qwen3-VL-Reranker-2B \
  --model-name Qwen3-VL-Reranker-2B \
  --engine-dir-name engine_in1024 \
  --max-input-len 1024 \
  --max-kv-cache-capacity 1024
```

The Task1 EdgeLLM LLM engine was built with maximum input length 4096 and KV
capacity 8192. Its runtime profile is named `max-input-4096`. Build/export the
4B model with TensorRT-Edge-LLM INT4 AWQ and place the resulting files at:

```text
/path/to/workspace/Qwen3-VL-4B-Instruct/engines/llm_in4096_kv8192/
/path/to/workspace/Qwen3-VL-4B-Instruct/engines/visual/
```

Reference engine checksums from the machine that produced the results:

| Engine | SHA-256 |
| --- | --- |
| SigLIP2 `visual_fp16.engine` | `ccef0a77ae8574f021a42aeac370775d7f530315b84b59096775bfc1e37c0a07` |
| Qwen3-VL-4B `llm.engine` (4096/8192) | `74ef16dc90647f17dd235c27b93515ace5c9384314738b494f019ba00cc4177b` |
| Reranker-2B `llm.engine` (1024/1024) | `b5e1d21324a60bf749e6d2f89ba9066aa997804928ecad0c23012a3439dc9efe` |

TensorRT engines are hardware/software-specific and exceed GitHub's file-size
limit. Rebuild them on the target Orin. Build logs and the reranker
quantization summary are in `reproduction_inputs/model_build_metadata/`.

## 4. Feature caches

Copy the committed caches into the normal runtime location:

```bash
mkdir -p outputs/cache
cp checkpoint/reproduction_inputs/caches/*.npz outputs/cache/
```

| Cache | SHA-256 |
| --- | --- |
| `task1_350_siglip2_pytorch_fp16_text_cache.npz` | `0a97391f90b5783287f77b7620595ba2b67e70824f0f49632892569687a24128` |
| `task1_350_siglip2_pytorch_fp32_text_cache.npz` | `176c3e2dbf183dc8877ff4a438d600874a5d4990653bd03d7f4e4e50cf7eae5a` |
| `food500_full_bank4940_siglip2_fp16_caption_cache.npz` | `f7faf176606e228546caeff3aca1724b4c43faca2fedc7d989d9d834f9681fe5` |
| `food500_full_bank4940_siglip2_pytorch_fp32_caption_cache.npz` | `25bd438999a63b4fff39e11d4fdefcfccdaf46af1c3cee4742f7612d7d27bf5a` |

## 5. Exact common configuration

Set these placeholders in the commands below to local absolute paths:

```text
TASK1_IMAGE_DIR=/folder/containing/img_*.jpg
TASK2_IMAGE_DIR=/folder/containing/class/image.jpg
SIGLIP_ENGINE=/path/to/visual_fp16.engine
EDGELLM_ROOT=/path/to/TensorRT-Edge-LLM
EDGELLM_WORKSPACE=/path/to/tensorrt-edgellm-workspace
```

Task1 corrected legacy logic is fixed by these effective settings:

- `task1_logic=legacy_siglip_qwen`
- prompt mode `present_possible`, maximum 96 generated tokens
- image limit `512 x 512` pixels
- SigLIP/Qwen fusion weights `0.25/0.75`
- global `threshold_ratio` selection, threshold `3.5`, ratio `0.85`
- skip-VLM relative visual gap `0.25`

Task2 uses caption text mode `caption`, `siglip_guarded`, gap `3.0`, SigLIP
top-5, and reranker top-5. EdgeLLM scoring uses the patched next-token logits.

## 6. Full quantized runs

Task1 full corrected legacy run:

```bash
python code/orin_task1_pipeline.py \
  --eval-samples 6756 --eval-first \
  --image-dir <TASK1_IMAGE_DIR> \
  --images-list dataset/MM-Food-100K/images_dishcovery_aligned_qwen3_counts.txt \
  --image-ground-truth-map dataset/MM-Food-100K/image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv \
  --task1-logic legacy_siglip_qwen \
  --skip-vlm-rel-gap-threshold 0.25 \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --text-cache outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit \
  --vlm-backend edgellm --edgellm-root <EDGELLM_ROOT> \
  --edgellm-workspace <EDGELLM_WORKSPACE> \
  --edgellm-model-name Qwen3-VL-4B-Instruct \
  --edgellm-runtime-mode persistent --edgellm-llm-engine-profile max-input-4096 \
  --measure \
  --output-json outputs/reproduced/task1_full_quantized.json \
  --predictions-csv outputs/reproduced/task1_full_quantized.csv
```

Task2 full quantized run:

```bash
python code/orin_task2_pipeline.py \
  --eval-all --image-dir <TASK2_IMAGE_DIR> \
  --manifest dataset/food500_subset/manifest.csv \
  --evaluation-json labels/evaluation_data.json \
  --caption-bank-json labels/evaluation_data.json --caption-text-mode caption \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --caption-cache outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz \
  --caption-cache-allow-mismatch --caption-cache-require-hit \
  --final-score-mode siglip_guarded --siglip-keep-gap 3.0 \
  --siglip-top-k 5 --rerank-top-k 5 \
  --reranker-size 2B --reranker-backend edgellm \
  --reranker-edgellm-score-mode logit_score \
  --edgellm-root <EDGELLM_ROOT> --edgellm-workspace <EDGELLM_WORKSPACE> \
  --edgellm-model-name Qwen3-VL-Reranker-2B \
  --edgellm-llm-engine-dir <EDGELLM_WORKSPACE>/Qwen3-VL-Reranker-2B/engine_in1024/llm \
  --edgellm-visual-engine-dir <EDGELLM_WORKSPACE>/Qwen3-VL-Reranker-2B/engine/visual \
  --edgellm-runtime-mode persistent --measure --measure-ram \
  --output-json outputs/reproduced/task2_full_quantized.json \
  --predictions-csv outputs/reproduced/task2_full_quantized.csv
```

## 7. Candidate-list ablations

Task1 quantized ablation:

```bash
python code/task1_candidate_sweep.py \
  --runs legacy_all --eval-first \
  --image-dir <TASK1_IMAGE_DIR> --images-list dataset/350subset/task1/images.txt \
  --image-ground-truth-map dataset/MM-Food-100K/image_ground_truth_rows.csv \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --text-cache outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit \
  --vlm-backend edgellm --edgellm-root <EDGELLM_ROOT> \
  --edgellm-workspace <EDGELLM_WORKSPACE> \
  --edgellm-model-name Qwen3-VL-4B-Instruct \
  --edgellm-runtime-mode persistent --edgellm-llm-engine-profile max-input-4096 \
  --output-dir outputs/reproduced/task1_ablation_quantized \
  --report-md reports/reproduced_task1_ablation_quantized.md \
  --report-json reports/reproduced_task1_ablation_quantized.json
```

Task1 non-quantized ablation:

```bash
python code/task1_candidate_sweep.py \
  --runs legacy_all --eval-first \
  --image-dir <TASK1_IMAGE_DIR> --images-list dataset/350subset/task1/images.txt \
  --image-ground-truth-map dataset/MM-Food-100K/image_ground_truth_rows.csv \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --text-cache outputs/cache/task1_350_siglip2_pytorch_fp16_text_cache.npz --text-cache-require-hit \
  --vlm-backend transformers --qwen-model Qwen/Qwen3-VL-4B-Instruct --torch-dtype float16 \
  --output-dir outputs/reproduced/task1_ablation_fp16 \
  --report-md reports/reproduced_task1_ablation_fp16.md \
  --report-json reports/reproduced_task1_ablation_fp16.json
```

Task2 quantized ablation:

```bash
python code/task2_candidate_sweep.py \
  --runs all --eval-samples 350 --eval-first \
  --image-dir <TASK2_IMAGE_DIR> --images-list dataset/350subset/task2/images.txt \
  --evaluation-json labels/evaluation_data.json --caption-bank-json labels/evaluation_data.json \
  --caption-cache outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --reranker-backend edgellm --reranker-edgellm-score-mode logit_score \
  --edgellm-root <EDGELLM_ROOT> --edgellm-workspace <EDGELLM_WORKSPACE> \
  --edgellm-model-name Qwen3-VL-Reranker-2B \
  --edgellm-llm-engine-dir <EDGELLM_WORKSPACE>/Qwen3-VL-Reranker-2B/engine_in1024/llm \
  --edgellm-visual-engine-dir <EDGELLM_WORKSPACE>/Qwen3-VL-Reranker-2B/engine/visual \
  --edgellm-runtime-mode persistent --caption-cache-allow-mismatch --caption-cache-require-hit \
  --output-dir outputs/reproduced/task2_ablation_quantized \
  --report-md reports/reproduced_task2_ablation_quantized.md \
  --report-json reports/reproduced_task2_ablation_quantized.json
```

Task2 non-quantized ablation:

```bash
python code/task2_candidate_sweep.py \
  --runs all --eval-samples 350 --eval-first \
  --image-dir <TASK2_IMAGE_DIR> --images-list dataset/350subset/task2/images.txt \
  --evaluation-json labels/evaluation_data.json --caption-bank-json labels/evaluation_data.json \
  --caption-cache outputs/cache/food500_full_bank4940_siglip2_fp16_caption_cache.npz \
  --siglip-backend tensorrt_engine --siglip-trt-engine <SIGLIP_ENGINE> \
  --reranker-backend sentence_transformers --reranker-size 2B --torch-dtype float16 \
  --caption-cache-allow-mismatch --caption-cache-require-hit \
  --output-dir outputs/reproduced/task2_ablation_fp16 \
  --report-md reports/reproduced_task2_ablation_fp16.md \
  --report-json reports/reproduced_task2_ablation_fp16.json
```

## 8. RAM and FP32 diagnostic runs

Use the same Task1/Task2 commands with the 350-image manifests and add
`--measure-ram --ram-sample-interval-ms 500`. For the FP32-SigLIP baselines,
replace the SigLIP TensorRT arguments with:

```text
--siglip-backend pytorch --siglip-torch-dtype float32
```

Keep Qwen/reranker at `--torch-dtype float16`. The paper RAM value is
`ram.delta_system_used_mib`, defined as peak system-used RAM during inference
minus system-used RAM before model loading. Do not substitute peak process RSS.

## 9. Expected outputs

Successful reproduction should approach the values in `rebuttal_result.md`:

- Task1 full quantized: F1 `0.772955`, average latency `0.9228 s`
- Task2 full quantized: caption accuracy `0.692553`, average latency `0.9774 s`
- Task1 quantized 350 RAM: `2475.1 MiB`
- Task2 quantized RAM: `2517.6 MiB`

Minor latency and RAM variation is expected with background load, thermal
state, JetPack/TensorRT versions, and engine rebuilds. Accuracy must be compared
using the exact manifests and effective settings recorded in each raw JSON.
