# Experiments log

Record the dataset project, export version, and ZIP hash for each run. Include the split counts and class mapping, starting checkpoint, training settings, hardware, evaluation split and metrics, and paths to artifacts.

| Experiment | Status | Dataset and split | Configuration | Evaluation and weights |
| --- | --- | --- | --- | --- |
| Model A · smoke test | Complete | Damagecriteria export v1. 24 train and 12 validation images. | Pretrained YOLOv8n, 1 epoch, 640 px, batch 4, seed 42, RTX 3080 | Precision, recall, mAP@50, and mAP@50–95 were all 0 on the smoke validation subset. [Metrics](models/baseline/smoke/results.csv) · [Checkpoint](models/baseline/smoke/weights/best.pt) |
| Model A · full baseline | Evaluated | Damagecriteria fork, YOLOv8 export v1. 676 train, 193 validation, 92 test. | Pretrained YOLOv8n, 50 epochs, 640 px, batch 8, seed 42, RTX 3080 | Held-out precision 19.26%, recall 4.04%, mAP@50 2.66%, mAP@50–95 0.91%. [Metrics](outputs/reports/baseline-test/evaluation.json) · [Checkpoint](models/baseline/baseline/weights/best.pt) |
| Model A · reviewed dataset | Evaluated | Damagecriteria export v1 with 12 photo pairs reviewed. 670 train, 187 validation, 92 test. | Pretrained YOLOv8n, 50 epochs, 640 px, batch 8, seed 42, RTX 3080 | Held-out precision 31.14%, recall 2.57%, mAP@50 2.16%, mAP@50–95 0.71%. [Metrics](outputs/reports/review-comparison/reviewed-test/evaluation.json) · [Checkpoint](models/baseline/reviewed/baseline/weights/best.pt) |
| Model B · comic fine-tuning | Planned | Team comic photos and annotations pending | Fine-tune Model A using the comic training split | Pending |

Compare both models on the same held-out comic test split. Keep images of each physical comic in a single split.

## Public dataset v1 inspection

The verified ZIP SHA-256 is b664657d1c6fc8ae187e257291db45bafe13d9665ad625a860ba81d903bf668b. All 961 images decoded and had label files. The detection box audit accepted 3,236 of 3,281 annotation rows. It flagged 37 boxes with normalized edge overruns smaller than 0.000003 and 8 polygon-format rows with normalized, nonzero-area geometry. The inspector found zero exact image duplicates across splits.

The annotated samples show a hand-drawn circle around printed text in the annotations class and clusters of specks in the spot class. A mark example overlaps the background and cover artwork, so that class needs further review before any class mapping decision. [Local inspection report](outputs/reports/Book-Defect-Detection.v1i.yolov8/20261130T224234900676Z/inspection.md)

Preparation preserved the three splits and retained 3,023 boxes across eight classes. It removed the barcode and label annotations, clipped 35 retained boxes with rounding-sized edge overflows, and converted eight normalized polygons to boxes. The prepared data passed cross-split checks for identical image bytes and matching Roboflow source filenames. [Preparation summary](datasets/processed/baseline/preparation.json)

The smoke test used the Ultralytics YOLOv8n release checkpoint, SHA-256 f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36. The run record includes the exact sample list and training settings. [Smoke run record](models/baseline/smoke/run.json)

The full evaluation used the best checkpoint from the completed baseline run on the 92 held-out test images and their 277 ground-truth boxes. The checkpoint SHA-256 is 1d2ecb82b179856348d2f8460441694b0a8045557e24d0cef03c572cb95ab312. [Training curves](models/baseline/baseline/results.png) · [Per-class test results](outputs/reports/baseline-test/per_class.csv) · [Test confusion matrix](outputs/reports/baseline-test/confusion_matrix.png)

## Reviewed dataset comparison

Both runs started from the same pretrained weights and used the same training settings. The reviewed run applied choices for 12 photo pairs and added 10 mark boxes on one retained training photo. Both checkpoints were scored on the same 187 reviewed validation images and the same 92 held-out test images.

| Split | Checkpoint | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Reviewed validation | [Original](outputs/reports/review-comparison/original-val/evaluation.json) | 43.56% | 3.94% | 3.52% | 1.45% |
| Reviewed validation | [Reviewed](outputs/reports/review-comparison/reviewed-val/evaluation.json) | 17.03% | 5.06% | 4.33% | 1.73% |
| Held-out test | [Original](outputs/reports/review-comparison/original-test/evaluation.json) | 19.26% | 4.04% | 2.66% | 0.91% |
| Held-out test | [Reviewed](outputs/reports/review-comparison/reviewed-test/evaluation.json) | 31.14% | 2.57% | 2.16% | 0.71% |

Validation mAP@50 increased by 0.81 percentage points. On the held-out test, mAP@50 fell by 0.50 points and recall fell by 1.47 points. The original checkpoint remains the stronger baseline by held-out mAP and recall. These results describe one seed and this 12-pair review. [Reviewed training curves](models/baseline/reviewed/baseline/results.png) · [Review record](datasets/processed/baseline_review_draft/review.json)
