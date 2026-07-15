# Rebuttal Results Checkpoint

Generated: `2026-07-13`

This checkpoint collects the rebuttal results for Task1 and Task2. It keeps the quantized and non-quantized candidate-list ablations separately, reports the full-dataset quantized runs for both tasks, and uses the FP32-SigLIP normal inference runs as the main baseline for memory/latency/accuracy comparisons.

## Metric Definitions

| Metric | Definition |
| --- | --- |
| Task1 quality | Multi-label ingredient micro-F1. |
| Task2 quality | Caption top-1 accuracy; class top-1 accuracy is secondary. |
| Average latency | `benchmark.avg_latency_per_query_sec`, excluding model/text-bank loading. |
| Real RAM usage | `ram.delta_system_used_mib`: peak system RAM during the run minus system RAM before model loading. |
| Peak process RSS | Diagnostic process-tree RSS peak. Do not use it as the paper RAM number. |

Use `ram.delta_system_used_mib` as the RAM value in the paper. For Task1 full inference, RAM was not sampled on the full run, so the Task1 full RAM value is taken from the same-configuration 350-image quantized run.

## Source Artifacts

All files used by this summary are copied under `checkpoint/source_artifacts/`.

| Artifact | Used for |
| --- | --- |
| `source_artifacts/task1_full_siglip_fp16_qwen4b_awq_int4_legacy.json` | Corrected Task1 full quantized inference |
| `source_artifacts/task1_ram_350_siglip_fp16_qwen4b_awq_int4_legacy.json` | Task1 quantized 350-subset RAM/latency |
| `source_artifacts/task1_ram_350_siglip_fp32_qwen4b_fp16_legacy.json` | Task1 FP32-SigLIP baseline RAM/latency |
| `source_artifacts/task1_ram_350_siglip_fp16trt_qwen4b_fp16_legacy.json` | Task1 FP16 normal reference |
| `source_artifacts/task2_full_siglip_fp16_reranker2b_int4.json` | Task2 full quantized inference |
| `source_artifacts/task2_ram_350_siglip_fp32_reranker2b_fp16_oldconfig.json` | Task2 FP32-SigLIP baseline RAM/latency |
| `source_artifacts/task2_ram_350_siglip_fp16trt_reranker2b_fp16_oldconfig.json` | Task2 FP16 normal reference |
| `source_artifacts/task1_candidate_sweep_legacy_350_report.md/json` | Task1 quantized candidate ablation |
| `source_artifacts/task1_candidate_sweep_legacy_350_fp16_transformers_report.md/json` | Task1 non-quantized candidate ablation |
| `source_artifacts/task2_candidate_sweep_quantized_edgellm_int4_fullbank_report.md/json` | Task2 quantized candidate ablation |
| `source_artifacts/task2_candidate_sweep_original350_all_fullbank.md/json` | Task2 non-quantized candidate ablation |
| `source_artifacts/task1_candidate_sweep_legacy_350/` | Raw Task1 quantized sweep outputs |
| `source_artifacts/task1_candidate_sweep_legacy_350_fp16_transformers/` | Raw Task1 non-quantized sweep outputs |
| `source_artifacts/task2_candidate_sweep_quantized_edgellm_int4_fullbank/` | Raw Task2 quantized sweep outputs |
| `source_artifacts/task2_candidate_sweep_original350_all_fullbank/` | Raw Task2 non-quantized sweep outputs |

## Main Findings

- The corrected full Task1 quantized run reaches `F1=0.772955` on all `6756` images.
- The full Task2 quantized run reaches `caption_acc=0.692553` and `class_acc=0.885816` on `2820` images.
- Against the FP32-SigLIP baseline on Task1, quantization changes F1 by only `-0.00347`, while reducing average latency by `67.6%` and real RAM by `79.1%`.
- Against the FP32-SigLIP baseline on Task2, the quantized full run has similar caption accuracy (`-0.00459` absolute, with the caveat that the quantized row is full-dataset and the FP32 row is 350-subset), `2.84x` lower average latency, and `72.8%` lower real RAM.
- The ablation studies should be reported for both quantized and non-quantized models. The useful Task1 range is around top-15/top-25 depending on runtime. The useful Task2 range is top-5/top-7; dynamic candidates increase recall but are expensive.

## Paper Full-Dataset Table

This is the table currently written for the paper. It compares the quantized full-inference results against the non-quantized Stage 4-E baseline at 50W.

| Task | Score (Delta) | Avg. Time (Delta) | RAM Usage (Delta) |
| --- | ---: | ---: | ---: |
| Task 1 | 0.773 F1 (`-0.007`) | 0.923s (`5.81x` faster) | 2.42 GB (`4.78x` lower) |
| Task 2 | 0.693 Acc. (`-0.012`) | 0.980s (`1.87x` faster) | 2.55 GB (`3.55x` lower) |

The implied Stage 4-E baselines are approximately:

| Task | Baseline Score | Baseline Avg. Time | Baseline RAM |
| --- | ---: | ---: | ---: |
| Task 1 | 0.780 F1 | 5.36s | 11.57 GB |
| Task 2 | 0.705 Acc. | 1.83s | 9.05 GB |

### Why These Deltas Differ From The FP32 Tables Below

The paper table and the later FP32 comparison tables answer different questions.

The paper table compares against the original **Stage 4-E full-dataset baseline at 50W**. That is why the deltas are `-0.007` for Task1 and `-0.012` for Task2, and why the speedups are `5.81x` and `1.87x`.

The later checkpoint tables compare against the newer **350-subset FP32-SigLIP diagnostic runs**. Those runs were created mainly to measure RAM and isolate SigLIP precision effects. They are not the same baseline as Stage 4-E: they use a 350-image subset, fresh RAM sampling, and in Task2 the FP32 diagnostic row is not the same full-dataset Stage 4-E run used in the paper table.

For RAM, the numbers are close but not always textually identical because of unit and measurement definitions:

- Task1 quantized RAM: `2475.1 MiB = 2.42 GiB`, written as `2.42 GB/GiB` in the paper table.
- Task2 quantized RAM: internal sampler gives `2517.6 MiB = 2.46 GiB`; the overnight external wrapper gives `2545.2 MiB`, which rounds naturally to `2.55 GB` in the paper table.
- The ratios in the paper table use the Stage 4-E baseline RAM values, not the later 350-subset FP32 comparison rows.

Therefore, keep both sets of numbers but label them separately: use the paper table for the rebuttal/full-dataset claim, and use the FP32 tables below for diagnostic analysis of memory and SigLIP precision.

## Full-Dataset Quantized Inference

| Task | Rows | Runtime | Primary Metric | Secondary Metric | Avg Latency | P95 Latency | RAM Used |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Task1 | 6756 | SigLIP2 FP16 TensorRT + Qwen3-VL-4B AWQ INT4 EdgeLLM | F1 `0.772955` | Precision `0.786182`, recall `0.760165` | 0.923s | 2.528s | 2475.1 MiB / 2.42 GiB |
| Task2 | 2820 | SigLIP2 FP16 TensorRT + Qwen3-VL-Reranker-2B INT4 EdgeLLM | Caption acc `0.692553` | Class acc `0.885816` | 0.977s | 2.047s | 2517.6 MiB / 2.46 GiB |

Task1 RAM note: the full Task1 JSON does not contain a RAM block. The RAM value above is from the 350-image run with the same corrected legacy quantized configuration: `task1_ram_350_siglip_fp16_qwen4b_awq_int4_legacy.json`.

Task2 RAM note: the internal measurement gives `2517.6 MiB`; the external overnight wrapper report gives `2545.2 MiB`. These are consistent. Use `2517.6 MiB` if using the same internal `delta_system_used_mib` definition across all rows.

The Task1 row from `source_artifacts/report.md` is still excluded because that old overnight Task1 run used the mismatched `confidence` prompt/fixed top-k configuration.

## Task1 Quantized vs FP32 Baseline

All rows use the same 350-image Task1 subset and `legacy_siglip_qwen` logic. The baseline requested here is the FP32-SigLIP normal inference run.

| Variant | SigLIP2 | Qwen Runtime | F1 | Delta vs FP32 Baseline | Avg Latency | P95 Latency | Real RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 baseline | FP32 PyTorch | Qwen3-VL-4B FP16 Transformers | 0.751227 | baseline | 3.038s | 9.184s | 11837.8 MiB / 11.56 GiB |
| Quantized | FP16 TensorRT | Qwen3-VL-4B AWQ INT4 EdgeLLM | 0.747755 | -0.003472 | 0.985s | 2.407s | 2475.1 MiB / 2.42 GiB |
| FP16 normal reference | FP16 TensorRT | Qwen3-VL-4B FP16 Transformers | 0.746122 | -0.005105 | 2.486s | 9.455s | 7284.0 MiB / 7.11 GiB |

Compared with the FP32 baseline, Task1 quantized inference is `3.08x` faster on average and saves `9362.7 MiB` (`9.14 GiB`) of measured real RAM, a `79.1%` RAM reduction.

## Task2 Quantized vs FP32 Baseline

The old Task2 full-run configuration uses caption text mode `caption`, `siglip_guarded`, `siglip_keep_gap=3.0`, `siglip_top_k=5`, and `rerank_top_k=5`. The FP32 baseline is the 350-subset FP32-SigLIP run with the same old configuration.

| Variant | Rows | SigLIP2 | Reranker Runtime | Caption Acc | Class Acc | Avg Latency | P95 Latency | Real RAM |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 baseline | 350 | FP32 PyTorch | Qwen3-VL-Reranker-2B FP16 Transformers | 0.697143 | 0.891429 | 2.780s | 6.191s | 9267.0 MiB / 9.05 GiB |
| Quantized full run | 2820 | FP16 TensorRT | Qwen3-VL-Reranker-2B INT4 EdgeLLM | 0.692553 | 0.885816 | 0.977s | 2.047s | 2517.6 MiB / 2.46 GiB |
| FP16 normal reference | 350 | FP16 TensorRT | Qwen3-VL-Reranker-2B FP16 Transformers | 0.682857 | 0.880000 | 2.203s | 5.797s | 5244.5 MiB / 5.12 GiB |

Compared with the FP32 baseline, Task2 quantized inference is `2.84x` faster on average and saves `6749.4 MiB` (`6.59 GiB`) of measured real RAM, a `72.8%` RAM reduction. The accuracy difference is small (`-0.00459` caption accuracy), but note that the quantized row is full-dataset while the FP32 baseline row is 350-subset.

## Task1 Candidate Ablation: Quantized Model

Configuration: SigLIP2 FP16 TensorRT, Qwen3-VL-4B AWQ INT4 EdgeLLM, legacy Qwen prompt/fusion/selector, skip-VLM gap `0.25`.

| Run | Candidate Mode | Candidates avg/min/p95/max | F1 | Precision | Recall | Avg Latency | P95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_fixed_top10 | fixed_topk | 10.0/10/10.0/10 | 0.742812 | 0.742812 | 0.742812 | 0.868s | 1.958s |
| legacy_fixed_top15 | fixed_topk | 15.0/15/15.0/15 | 0.757282 | 0.767213 | **0.747604** | 0.925s | 2.032s |
| legacy_fixed_top20 | fixed_topk | 20.0/20/20.0/20 | **0.757877** | 0.787931 | 0.730032 | 0.978s | 2.359s |
| legacy_fixed_top25 | fixed_topk | 25.0/25/25.0/25 | 0.747710 | 0.780870 | 0.717252 | 1.077s | 3.261s |
| legacy_fixed_top30 | fixed_topk | 30.0/30/30.0/30 | 0.745964 | **0.796733** | 0.701278 | 1.244s | 3.900s |
| legacy_dynamic | dynamic_relative_delta | 13.2/10/33.6/50 | 0.741235 | 0.776224 | 0.709265 | 0.998s | 2.706s |
| legacy_siglip_qwen | archived legacy sizing | 12.9/8/22.0/22 | 0.747755 | 0.764608 | 0.731629 | 0.978s | 2.385s |

Quantized Task1 ablation conclusion: fixed top-20 is best by F1, but fixed top-15 is almost tied and has slightly lower latency. The archived legacy sizing is the configuration used for the corrected full run to preserve comparability with the original logic.

## Task1 Candidate Ablation: Non-Quantized Model

Configuration: SigLIP2 PyTorch FP16, Qwen3-VL-4B FP16 Transformers, legacy Qwen prompt/fusion/selector, skip-VLM gap `0.25`.

| Run | Candidate Mode | Candidates avg/min/p95/max | F1 | Precision | Recall | Avg Latency | P95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| legacy_fixed_top10 | fixed_topk | 10.0/10/10.0/10 | 0.739903 | 0.748366 | 0.731629 | 1.876s | 4.924s |
| legacy_fixed_top15 | fixed_topk | 15.0/15/15.0/15 | 0.743134 | 0.751634 | **0.734824** | 2.044s | 7.158s |
| legacy_fixed_top20 | fixed_topk | 20.0/20/20.0/20 | 0.746929 | 0.766387 | 0.728435 | 2.206s | 9.616s |
| legacy_fixed_top25 | fixed_topk | 25.0/25/25.0/25 | **0.749795** | **0.770658** | 0.730032 | 2.397s | 11.997s |
| legacy_fixed_top30 | fixed_topk | 30.0/30/30.0/30 | 0.742574 | 0.767918 | 0.718850 | 2.540s | 14.200s |
| legacy_dynamic | dynamic_relative_delta | 13.1/10/32.1/50 | 0.740313 | 0.764906 | 0.717252 | 2.227s | 6.336s |
| legacy_siglip_qwen | archived legacy sizing | 12.9/8/22.0/22 | 0.743694 | 0.757877 | 0.730032 | 2.121s | 6.680s |

Non-quantized Task1 ablation conclusion: fixed top-25 has the best F1, but top-20 is close and faster. Increasing to top-30 hurts recall and adds latency.

## Task2 Candidate Ablation: Quantized Model

Configuration: SigLIP2 FP16 TensorRT, Qwen3-VL-Reranker-2B INT4 EdgeLLM, full caption bank (`4940` captions), `siglip_guarded`, `siglip_keep_gap=3.0`.

| Run | Candidates avg/min/max | Caption Acc/F1 | Class Acc/F1 | Truth in Candidates | Qwen Pairs | Avg Latency | P95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_top3 | 3.0/3/3 | 0.665714 | **0.882857** | 0.802857 | 783 | **0.691s** | **1.334s** |
| fixed_top5 | 5.0/5/5 | 0.671429 | 0.874286 | 0.868571 | 1305 | 1.052s | 2.111s |
| fixed_top7 | 7.0/7/7 | 0.688571 | **0.882857** | 0.928571 | 1827 | 1.388s | 2.871s |
| fixed_top10 | 10.0/10/10 | 0.680000 | 0.862857 | **0.951429** | 2610 | 1.937s | 3.984s |
| dynamic | 6.8/3/15 | **0.691429** | 0.862857 | 0.937143 | 2121 | 1.565s | 4.415s |

Quantized Task2 ablation conclusion: dynamic gives the best caption accuracy, but fixed top-7 is the better balanced point because it is nearly tied in caption accuracy, has better class accuracy, and is faster.

## Task2 Candidate Ablation: Non-Quantized Model

Configuration: SigLIP2 PyTorch FP16, Qwen3-VL-Reranker-2B FP16 Transformers, full caption bank (`4940` captions), `siglip_guarded`, `siglip_keep_gap=3.0`.

| Run | Candidates avg/min/max | Caption Acc/F1 | Class Acc/F1 | Truth in Candidates | Qwen Pairs | Avg Latency | P95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_top3 | 3.0/3/3 | 0.665714 | 0.897143 | 0.765714 | 810 | 1.421s | 3.502s |
| fixed_top5 | 5.0/5/5 | 0.711429 | **0.905714** | 0.865714 | 1350 | 2.103s | 5.359s |
| fixed_top7 | 7.0/7/7 | **0.717143** | 0.902857 | 0.914286 | 1890 | 2.794s | 7.282s |
| fixed_top10 | 10.0/10/10 | 0.711429 | 0.897143 | 0.954286 | 2700 | 3.885s | 10.318s |
| dynamic | 29.0/12/150 | 0.697143 | 0.857143 | **0.985714** | 8921 | 11.916s | 45.017s |

Non-quantized Task2 ablation conclusion: fixed top-7 has the best caption accuracy, while fixed top-5 is the best balanced point because it has the best class accuracy and much lower latency than top-7. Dynamic selection is too expensive and reduces final top-1 accuracy despite the highest truth-in-candidates rate.

## Paper Framing

The corrected Task1 experiments show that the earlier gap was a configuration issue rather than a quantization failure. With the legacy prompt and selection logic restored, the quantized Task1 run is close to the FP32-SigLIP baseline in F1 while being much faster and much smaller.

For Task2, the INT4 EdgeLLM reranker preserves strong full-dataset performance and has a large deployment advantage in memory and latency. Candidate-list ablations show that the best operating point is not simply the largest candidate set: Task1 prefers moderate lists, and Task2 prefers top-5/top-7 depending on whether latency or caption accuracy is prioritized.
