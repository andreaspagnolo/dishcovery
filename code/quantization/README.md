# Quantization Helpers

These scripts reproduce the Jetson Orin quantization work for the supporting
models that sit beside the already working Qwen3-VL-4B EdgeLLM Task 1 backend.

## SigLIP2 Visual Encoder

Stable path:

```text
visual.onnx -> TensorRT FP16 engine
```

Experimental path:

```text
visual.onnx -> ONNX Runtime INT4 weight-only QDQ -> TensorRT build attempt
visual.onnx -> ONNX Runtime calibrated INT8 MatMul QDQ -> TensorRT FP16 fallback engine
```

Run:

```bash
/home/danilopau/models_quant/onnx_tools_env/bin/python \
  code/quantization/build_siglip2_visual_engines.py \
  --siglip-onnx /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/models/onnx/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx \
  --output-dir /home/danilopau/models_quant/siglip2_visual \
  --trtexec /usr/src/tensorrt/bin/trtexec
```

Observed result on this Orin:

- FP16 TensorRT engine built: `/home/danilopau/models_quant/siglip2_visual/visual_fp16.engine`
- FP16 random-input benchmark: 143.474 ms mean latency, 6.976 qps
- INT8 MatMul-only QDQ TensorRT engine built: `/home/danilopau/models_quant/siglip2_visual/visual_int8_matmul_qdq_8calib_minmax.engine`
- INT8 MatMul-only benchmark: 112.126 ms mean latency, 8.884 qps
- INT8 engine size: 1.1 GB vs 2.2 GB for the FP16 engine
- INT8 Conv+MatMul QDQ ONNX generated, but TensorRT rejected the Conv bias `DequantizeLinear` pattern
- INT4 symmetric QDQ ONNX generated, TensorRT rejected non-positive scales
- INT4 asymmetric QDQ ONNX generated, TensorRT rejected INT4 initializer import
- No SigLIP2 INT4 TensorRT engine was built

Reproduce the successful INT8 buildability check:

```bash
/home/danilopau/miniconda3/envs/dishcovery_andrea/bin/python -u \
  code/quantization/quantize_onnx_int8_static.py \
  --input /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/models/onnx/ViT-gopt-16-SigLIP2-384-ONNX/visual.onnx \
  --output /home/danilopau/models_quant/siglip2_visual/visual_int8_matmul_qdq_8calib_minmax.onnx \
  --image-dir /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/MM-Food-100K-images-filtered \
  --images-list /home/danilopau/Desktop/andrea_dishcovery_demo/food100k_orin/dataset/images_dishcovery_aligned_qwen3_counts.txt \
  --input-name pixel_values \
  --num-calibration-images 8 \
  --batch-size 1 \
  --calibration-method minmax \
  --calib-max-intermediate-outputs 64 \
  --op-types MatMul

/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/danilopau/models_quant/siglip2_visual/visual_int8_matmul_qdq_8calib_minmax.onnx \
  --saveEngine=/home/danilopau/models_quant/siglip2_visual/visual_int8_matmul_qdq_8calib_minmax.engine \
  --fp16 \
  --shapes=pixel_values:1x3x384x384 \
  --memPoolSize=workspace:4096 \
  --duration=20 \
  --warmUp=200
```

The 8-image INT8 calibration is only a buildability and latency result. Before
using it for paper numbers, compare retrieval/candidate-recall accuracy against
the FP16 engine or PyTorch FP16 SigLIP2 on the exact task split.

Keep the pipeline default on `--siglip-backend pytorch` unless ONNX Runtime
TensorRT EP is installed and validated with `--siglip-backend tensorrt`.

## Qwen3-VL-Reranker-2B

Run:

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

Observed result on this Orin:

- Quantization return code: 0
- Export return code: 0
- LLM engine build return code: 0
- Visual engine build return code: 0
- LLM engine: `/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/llm/llm.engine`
- Visual engine: `/home/danilopau/tensorrt-edgellm-workspace/Qwen3-VL-Reranker-2B/engine/visual/visual/visual.engine`

The engines are built artifacts only. Do not use them as the paper result until
the reranker output semantics and top-1/top-5 accuracy are checked against the
PyTorch reranker on the same image-caption pairs.
