# Results and evaluation

The following SAF values are transcribed from Table 1 of the supplied manuscript. Entries are **Mask AP₅₀:₉₅ / Mask AP₅₀**. The last column is average Mask AP₅₀:₉₅ across seven datasets, not pooled-image AP.

| Model | WebTest | MSU | KFuji | Mango | StrawDI | Tomato | WebOOD | Average |
|---|---|---|---|---|---|---|---|---|
| YOLO26m-seg, 640² | 53.94 / 75.24 | 49.33 / 76.43 | 49.45 / 74.45 | 92.25 / 97.28 | 70.29 / 88.75 | 57.48 / 80.86 | 62.28 / 79.39 | 62.14 |
| DINOv3+M2F, short640/max1024 | 58.86 / 74.57 | 56.57 / 76.80 | 46.64 / 71.72 | 92.69 / 96.43 | 71.34 / 84.25 | 65.79 / 80.93 | 63.32 / 79.24 | 65.03 |
| RF-DETR-XL, 624² | 64.01 / 79.51 | 60.14 / 80.46 | 48.39 / 75.49 | 94.21 / 97.06 | 75.33 / 90.03 | 72.95 / 87.47 | 68.38 / 82.66 | 69.06 |

Test image counts: **1,035 / 299 / 193 / 127 / 200 / 6 / 395**, totaling 2,255. COCO Mask AP₅₀:₉₅ averages IoU thresholds 0.50:0.05:0.95. maxDets is 100. Five orchard test sets use the fixed polygon annotations used by the study; do not substitute differently annotated native masks. Category mapping is class-agnostic fruit.

```bash
python -m saf.evaluate --gt data/test.coco.json   --predictions outputs/predictions.coco.json --output outputs/metrics.json
```

Run separately per test set, then average the seven AP values. Use unthresholded model prediction scores for AP; the 0.30 confidence threshold in demo overlays is only for display. RF native inference restores original-size mask logits, takes the foreground top100, and adds no NMS/TTA. YOLO evaluation uses its native NMS at IoU 0.7.

## Demo checkpoint

The videos and image gallery show SAF-RF-DETR-XL predictions from the released E22 / step25806 checkpoint. Seven supplied compressed videos are included unchanged, with four in-domain and three OOD examples. The [image gallery](../assets/in_domain_ood_comparison.png) is included as a PNG. Animated previews appear directly in the [README](../README.md#see-it-work).

## Validation scope of this package

Release checks cover Python/shell syntax, vocabulary counts, coordinate mapping, mask selection/deduplication, BLOOM prompt construction, command-line dry runs, and available CPU backend configuration/imports. Preparing this package does not rerun the paper's training, paid APIs, or GPU benchmarks.
