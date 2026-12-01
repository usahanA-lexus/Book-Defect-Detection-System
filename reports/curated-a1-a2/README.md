# Curated YOLOv8n results

Both runs used the same approved dataset, pretrained weights, seed 42, batch 8, and 50 epochs. The frozen dataset has 100 training, 30 validation, and 30 test photos with 463 labeled boxes.

| Run | Validation mAP@50 | Validation mAP@50–95 | Correct / false detections at 0.25 |
| --- | ---: | ---: | ---: |
| A1 · 640 px | 7.67% | 2.3312% | 4 / 7 |
| A2 · 960 px | 4.27% | 2.3326% | 2 / 5 |

The validation mAP@50–95 rule selected A2 by 0.0014 percentage points. Only A2 was scored on the held-out test set. Its test mAP@50 was 1.88% and mAP@50–95 was 0.54%. At confidence 0.25, it produced 0 correct detections and 18 false detections and missed all 111 labeled defects.

- [Comparison metrics and training resources](comparison.json)
- [Dataset audit with counts by class and split](dataset-audit.json)
- [Held-out test metrics by defect class](heldout-per-class.csv)
- [Held-out test confusion matrix](heldout-confusion-matrix.png)

The CSV's confusion counts come from the low-confidence evaluation. The counts at confidence 0.25 come from a separate pass at that cutoff.
