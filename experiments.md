# Experiments log

Record the dataset project, export version, and ZIP hash for each run. Include the split counts and class mapping, starting checkpoint, training settings, hardware, evaluation split and metrics, and paths to artifacts.

| Experiment | Status | Dataset and split | Configuration | Evaluation and weights |
| --- | --- | --- | --- | --- |
| Model A · smoke test | Complete | Damagecriteria export v1. 24 train and 12 validation images. | Pretrained YOLOv8n, 1 epoch, 640 px, batch 4, seed 42, RTX 3080 | Precision, recall, mAP@50, and mAP@50–95 were all 0 on the smoke validation subset. [Metrics](models/baseline/smoke/results.csv) |
| Model A · full baseline | Evaluated | Damagecriteria fork, YOLOv8 export v1. 676 train, 193 validation, 92 test. | Pretrained YOLOv8n, 50 epochs, 640 px, batch 8, seed 42, RTX 3080 | Held-out precision 19.26%, recall 4.04%, mAP@50 2.66%, mAP@50–95 0.91%. [Metrics](outputs/reports/baseline-test/evaluation.json) · [Checkpoint](models/baseline/baseline/weights/best.pt) |
| Model A · reviewed dataset | Evaluated | Damagecriteria export v1 with 12 photo pairs reviewed. 670 train, 187 validation, 92 test. | Pretrained YOLOv8n, 50 epochs, 640 px, batch 8, seed 42, RTX 3080 | Held-out precision 31.14%, recall 2.57%, mAP@50 2.16%, mAP@50–95 0.71%. [Metrics](outputs/reports/review-comparison/reviewed-test/evaluation.json) · [Checkpoint](models/baseline/reviewed/baseline/weights/best.pt) |
| Comic adaptation · final C3-r2 | Evaluated | 441 training views and 30 validation photos from two held-out issues. | B2 initialization, 45 epochs, 640 px, batch 8, seed 42 | Full frame at 0.173405 found 1 of 8 defects with 19 false positives. [Final report](reports/final-demo%20as%20of%2012_02_26/README.md) |
| Comic adaptation · C3-r2 TTA | Reproduced | Same frozen 30-photo validation split and eight labels. | Same checkpoint, 640 px full frame with test-time augmentation | Balanced found 1 of 8 defects with 13 false positives. High sensitivity found 2 of 8 with 31 false positives. [Exact preset metrics](reports/final-demo%20as%20of%2012_02_26/tta-validation.json) |

Comic comparisons used the same two held-out validation issues. The separate final test set was kept sealed.

## Public dataset v1 inspection

The verified ZIP SHA-256 is b664657d1c6fc8ae187e257291db45bafe13d9665ad625a860ba81d903bf668b. All 961 images decoded and had label files. The detection box audit accepted 3,236 of 3,281 annotation rows. It flagged 37 boxes with normalized edge overruns smaller than 0.000003 and 8 polygon-format rows with normalized, nonzero-area geometry. The inspector found zero exact image duplicates across splits.

The annotated samples show a hand-drawn circle around printed text in the annotations class and clusters of specks in the spot class. A mark example overlaps the background and cover artwork, so that class needs further review before any class mapping decision. [Roboflow export audit](reports/roboflow-v1/inspection.md)

Preparation preserved the three splits and retained 3,023 boxes across eight classes. It removed the barcode and label annotations, clipped 35 retained boxes with rounding-sized edge overflows, and converted eight normalized polygons to boxes. The prepared data passed cross-split checks for identical image bytes and matching Roboflow source filenames. [Preparation summary](datasets/processed/baseline/preparation.json)

The smoke test used the Ultralytics YOLOv8n release checkpoint, SHA-256 f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36. The run record includes the exact sample list and training settings. [Smoke run record](models/baseline/smoke/run.json)

The full evaluation used the best checkpoint from the completed baseline run on the 92 held-out test images and their 277 ground-truth boxes. The checkpoint SHA-256 is 1d2ecb82b179856348d2f8460441694b0a8045557e24d0cef03c572cb95ab312. [Training curves](models/baseline/baseline/results.png) · [Per-class test results](outputs/reports/baseline-test/per_class.csv) · [Test confusion matrix](outputs/reports/baseline-test/confusion_matrix-local.png)

## Reviewed dataset comparison

Both runs started from the same pretrained weights and used the same training settings. The reviewed run applied choices for 12 photo pairs and added 10 mark boxes on one retained training photo. Both checkpoints were scored on the same 187 reviewed validation images and the same 92 held-out test images.

| Split | Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Reviewed validation | [Original](outputs/reports/review-comparison/original-val/evaluation.json) | 43.56% | 3.94% | 3.52% | 1.45% |
| Reviewed validation | [Reviewed](outputs/reports/review-comparison/reviewed-val/evaluation.json) | 17.03% | 5.06% | 4.33% | 1.73% |
| Held-out test | [Original](outputs/reports/review-comparison/original-test/evaluation.json) | 19.26% | 4.04% | 2.66% | 0.91% |
| Held-out test | [Reviewed](outputs/reports/review-comparison/reviewed-test/evaluation.json) | 31.14% | 2.57% | 2.16% | 0.71% |

Validation mAP@50 increased by 0.81 percentage points. On the held-out test, mAP@50 fell by 0.50 points and recall fell by 1.47 points. The original checkpoint remains the stronger baseline by held-out mAP and recall. These results describe one seed and this 12-pair review. [Reviewed training curves](models/baseline/reviewed/baseline/results.png) · [Review record](datasets/processed/baseline_review_draft/review.json)

## Confidence cutoff comparison

The original Model A checkpoint was evaluated on the same 92 test images with 277 labeled defects. Only the minimum confidence changed. These are per-box counts using a 0.50 overlap threshold.

| Confidence cutoff | Correct detections | False detections | Missed defects |
| --- | ---: | ---: | ---: |
| 0.001 | 39 | 9,187 | 238 |
| 0.25 | 6 | 38 | 271 |

The 0.25 cutoff removed 9,149 false detections and 33 correct detections. [Default report](outputs/reports/baseline-test/evaluation.json) · [0.25 report](outputs/reports/confidence-comparison/model-a-025/evaluation.json)

## Curated 640 and 960 px comparison

Both YOLOv8n runs used 100 approved training photos and 30 approved validation photos from `baseline_curated_v1`. The matched settings were 50 epochs, batch 8, seed 42, and the same pretrained checkpoint on the RTX 3080. [Dataset audit](reports/curated-a1-a2/dataset-audit.json)

| Run | Validation mAP@50 | Validation mAP@50–95 | Correct / false / missed at 0.25 | Training time | Peak GPU reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 at 640 px | 7.67% | 2.3312% | 4 / 7 / 94 | 6.06 min | 2.32 GiB |
| A2 at 960 px | 4.27% | 2.3326% | 2 / 5 / 96 | 6.74 min | 5.11 GiB |

The validation mAP@50–95 rule selected A2 by 0.0014 percentage points. Neither run found any of the seven validation boxes under 16 px at confidence 0.25. Only A2 was evaluated on the 30 held-out test photos after selection. It scored 1.88% mAP@50 and 0.54% mAP@50–95, with 0 correct detections and 18 false positives at confidence 0.25. [Shared results](reports/curated-a1-a2/README.md) · [Per-class test results](reports/curated-a1-a2/heldout-per-class.csv)

## Comic physical-damage experiments

- B2 added high-resolution tile inference and optional outline filtering. The first comic pilot added 10 labeled photos with 22 damage boxes and 18 verified clean crops to the B2 training mix. The pilot found up to 3 of 8 held-out defects at confidence 0.001 on its original benchmark and found none at 0.05.
- The 10-photo sanity test verified label loading and the tile coordinate round trip. Direct YOLO and the app each found 19 of 22 defects at confidence 0.05 on those training photos.
- C2 repeated the comic positives five times. C3 emphasized native damage crops and used mild augmentation. The fresh COCO-pretrained YOLOv8n control used the C3 recipe. Each run trained for 45 epochs with 640-pixel inputs and used the same 30 held-out photos for comparison. The final test set remained sealed.
- The final comparison decoded the original files through the app's image loader. C2 full-frame at confidence **0.278165** found **1 of 8** labeled defects and made **27 false detections** across 30 photos. Original B2 found **0 of 8** with **9 false detections** at the same cutoff and inference route. C2's mAP@50 was **0.47%**. All eight labeled defects came from one held-out issue. [B2 report](outputs/reports/physical-b1-b2/report.md) · [Comic pilot](outputs/reports/comic-pilot-v1/report.md) · [Controlled comparison](outputs/reports/comic-controlled-v1/report.md)
- The app pins C2 as the demo default and displays the model, inference route, and default cutoff. The batch damage importer opens photos ready to draw, saves boxes as they are drawn, and keeps the original image bytes by physical issue. Detector suggestions remain separate from training labels.

**Next.** Collect more clearly damaged comic photos from distinct physical issues. Use the damage importer and draw the visible defects. Keep future training photos separate from the two held-out issues.
