# Comic physical-damage pilot

The comic model started from the original B2 checkpoint and trained for 15 epochs at 640 px with seed 42 and batch size 8. The 207 training views comprised 179 original B2 views, 10 labeled comic photos with 22 defects, and 18 verified clean crops from three training issues.

The fixed final-epoch checkpoint and original B2 were scored on 30 photos from two different physical issues. Five photos from one issue contain eight defects. The other 25 photos were explicitly marked clean. Each correct detection changes recall by 12.5 percentage points.

Both checkpoints used the app inference route on the frozen, full-resolution validation photos with identical book outlines or fallbacks (6 full-frame fallback, 24 saved outline + tiles). Detection matching used IoU 0.50. AP uses predictions at or above 0.001. Inference times exclude image loading and outline calculation.

| Model | mAP@50 | mAP@50–95 | Median inference |
|---|---:|---:|---:|
| Original B2 | 0.0002 | 0.0000 | 42.0 ms |
| Comic fine-tune | 0.0004 | 0.0001 | 30.1 ms |

| Confidence | Model | Correct | Missed | FP | FP/photo | Precision | Recall | FP on clean photos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | Original B2 | 1 | 7 | 4970 | 165.67 | 0.02% | 12.5% | 4187 |
| 0.001 | Comic fine-tune | 3 | 5 | 4317 | 143.90 | 0.07% | 37.5% | 3736 |
| 0.05 | Original B2 | 0 | 8 | 242 | 8.07 | 0.00% | 0.0% | 174 |
| 0.05 | Comic fine-tune | 0 | 8 | 207 | 6.90 | 0.00% | 0.0% | 174 |
| 0.1 | Original B2 | 0 | 8 | 135 | 4.50 | 0.00% | 0.0% | 92 |
| 0.1 | Comic fine-tune | 0 | 8 | 114 | 3.80 | 0.00% | 0.0% | 97 |
| 0.25 | Original B2 | 0 | 8 | 39 | 1.30 | 0.00% | 0.0% | 26 |
| 0.25 | Comic fine-tune | 0 | 8 | 36 | 1.20 | 0.00% | 0.0% | 31 |
| 0.366478 | Original B2 | 0 | 8 | 16 | 0.53 | 0.00% | 0.0% | 12 |
| 0.366478 | Comic fine-tune | 0 | 8 | 21 | 0.70 | 0.00% | 0.0% | 18 |
| 0.5 | Original B2 | 0 | 8 | 6 | 0.20 | 0.00% | 0.0% | 4 |
| 0.5 | Comic fine-tune | 0 | 8 | 7 | 0.23 | 0.00% | 0.0% | 7 |

At matched recall, each cell gives the highest precision observed at that exact number of detected defects. A dash means the checkpoint never reached that count.

| Correct | Recall | Original B2 precision | Comic fine-tune precision |
|---:|---:|---:|---:|
| 1 | 12.5% | 0.17% | 0.15% |
| 2 | 25.0% | — | 0.13% |
| 3 | 37.5% | — | 0.07% |
| 4 | 50.0% | — | — |
| 5 | 62.5% | — | — |
| 6 | 75.0% | — | — |
| 7 | 87.5% | — | — |
| 8 | 100.0% | — | — |

The holdout contains 5 regions tagged as printed artwork or lettering. Print-attributed false alarms require at least 0.50 IoU with a confirmed print region. Print feedback covers only selected regions.

| Model at the app cutoff | FP overlapping confirmed print | Correct on spine/corner photos |
|---|---:|---:|
| Original B2 | 5 | No labeled defects |
| Comic fine-tune | 0 | No labeled defects |

At the app cutoff, B2 found 0 defects and made 16 false detections. The comic checkpoint found 0 defects and made 21 false detections.

Spine and corner photo labels serve as a proxy for edge performance. The single damage class does not distinguish wear types. The small holdout and absence of a B2-only continuation control limit conclusions about generalization or the specific contribution of comic examples.

[Examples at the app cutoff](examples-app.jpg) · [Examples at 0.25](examples-025.jpg) · [Precision-recall curve](precision-recall.png) · [Metrics](comparison.json) · [Original B2 confusion matrix at 0.25](b2/confusion_matrix.png) · [Comic pilot confusion matrix at 0.25](comic-pilot/confusion_matrix.png)

[Training curves](../../../models/baseline/comic-pilot-v1/baseline/results.png) · [Training configuration and timing](../../../models/baseline/comic-pilot-v1/baseline/run.json) · [Final comic checkpoint](../../../models/baseline/comic-pilot-v1/baseline/weights/last.pt)
