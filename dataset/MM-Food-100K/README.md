# MM-Food-100K Metadata

This directory contains the committed metadata used for the MM-Food-100K
experiments:

- `captions_cleaned.txt`: cleaned ingredient label vocabulary.
- `images.txt`: 14,119-row image list used by the full quantized Qwen3-VL/EdgeLLM run.
- `images_dishcovery_aligned_qwen3_counts.txt`: full aligned evaluation image list.
- `images_significant_subset_qwen3_350.txt`: 350-image benchmark subset.
- `image_ground_truth_rows.csv`: image-to-label-row map for the 14,119-row full quantized Qwen3-VL/EdgeLLM run.
- `image_ground_truth_rows_dishcovery_aligned_qwen3_counts.csv`: image-to-label-row map for the cleaned-label experiments.
- `image_ground_truth_rows_oldcaptions_aligned_qwen5_from_rawcsv_aliasmapped.csv`: image-to-label-row map for the original-caption alignment.

The actual MM-Food-100K image files are not committed. Restore them locally under:

```text
dataset/MM-Food-100K/images/
```
