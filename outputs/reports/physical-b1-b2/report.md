# Physical-damage localization at 640 px

Both YOLOv8n runs started from the same pretrained weights and used seed 42, batch 8, and 50 epochs. The final-epoch checkpoint is scored for both models. B2's training-time validation used full frames, so choosing the final epoch avoids selecting B2's checkpoint by a different inference pipeline.

B1 used 136 full images. B2 used 179 training views from 127 source photos, covering the same 289 known physical boxes with 336 box instances across crops. There were 61 1024 px positive tiles, 20 larger positive tiles, 67 full-image positive views and 31 verified clean background views.

B2 omitted 9 annotation-only photos from crop sampling because they lacked physical boxes and their source label files were not empty. B1 used the complete 136-photo split as requested.

The regular grid uses a 75% stride and anchors the final windows to the source edges. Larger windows and full-image context handle long or boundary-spanning defects. A training tile is rejected if it cuts through any known physical box. Every retained box is checked by mapping it back to its original coordinates. Unlabeled crops from positive photos are excluded. Reader-added annotations were removed from the positive taxonomy.

The 30 validation photos and 91 physical boxes stay in original coordinates. B2 uses 1024 px and 2048 px windows plus one full-image context pass, then translates detections back and runs global IoU 0.70 NMS. Both inference modes use confidence 0.001 for AP, one-to-one IoU thresholds 0.50 through 0.95, and a 300-detection limit per source file. The held-out test set was unused.

On the full frame, 7 validation boxes had a short side below 16 input pixels. For 7 of those, a fully containing tile raised the short side to at least 16 pixels. This is geometric detail available to the detector. The recall slices below show whether it was used.

| Mode | mAP@50 | mAP@50-95 | Precision | Recall | Windows per photo | Mean ms / photo | p95 ms / photo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b1-full | 0.26% | 0.13% | 1.39% | 2.20% | 1.0 | 11.8 | 13.6 |
| b2-tiled | 0.54% | 0.10% | 5.09% | 4.40% | 22.7 | 127.7 | 147.7 |
| b1-tiled | 0.05% | 0.02% | 0.69% | 2.20% | 22.7 | 146.0 | 181.3 |
| b2-full | 0.46% | 0.12% | 7.00% | 1.10% | 1.0 | 11.9 | 13.8 |

AP-table precision and recall are at the best F1 point. Timing excludes source-file decode and plotting. It includes cropping, prediction, and global NMS after warm-up, with up to eight windows per GPU batch.

| Mode | Confidence | Correct | Missed | FP per photo | Precision | Recall | Chips | Tears | Short side <16 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| b1-full | 0.001 | 10 | 81 | 22.97 | 1.43% | 10.99% | 4 / 30 | 3 / 7 | 0 / 7 |
| b1-full | 0.05 | 2 | 89 | 1.93 | 3.33% | 2.20% | 1 / 30 | 0 / 7 | 0 / 7 |
| b1-full | 0.1 | 1 | 90 | 1.13 | 2.86% | 1.10% | 1 / 30 | 0 / 7 | 0 / 7 |
| b1-full | 0.25 | 0 | 91 | 0.40 | 0.00% | 0.00% | 0 / 30 | 0 / 7 | 0 / 7 |
| b2-tiled | 0.001 | 31 | 60 | 287.73 | 0.36% | 34.07% | 12 / 30 | 4 / 7 | 3 / 7 |
| b2-tiled | 0.05 | 4 | 87 | 17.00 | 0.78% | 4.40% | 0 / 30 | 1 / 7 | 0 / 7 |
| b2-tiled | 0.1 | 4 | 87 | 8.57 | 1.53% | 4.40% | 0 / 30 | 1 / 7 | 0 / 7 |
| b2-tiled | 0.25 | 4 | 87 | 3.33 | 3.85% | 4.40% | 0 / 30 | 1 / 7 | 0 / 7 |

## What changed

At confidence 0.25, B1 full-frame detected 0 boxes and B2 tiled detected 4. Using tiled inference with B1's weights detected 1. Using full-frame inference with B2's weights detected 1. The crossed inference pass separates the contribution of inference views from the trained weights.

The comparisons use one seed and 30 photos. Tile sampling changes both the number of batches per epoch and the scale distribution of known defects. Large context views mean B2 is a tiled-plus-context pipeline. The small-defect bin uses the projected short side at 640 px on the original frame.

[Side-by-side examples at 0.25](validation-examples.jpg) | [Raw results and diagnostic slices](comparison.json) | [B1 confusion matrix](b1-full/confusion_matrix.png) | [B2 confusion matrix](b2-tiled/confusion_matrix.png)

[B1 training curves](../../../models/baseline/physical-b1-640/baseline/results.png) | [B2 training curves](../../../models/baseline/physical-b2-640/baseline/results.png) | [B1 scored checkpoint](../../../models/baseline/physical-b1-640/baseline/weights/last.pt) | [B2 scored checkpoint](../../../models/baseline/physical-b2-640/baseline/weights/last.pt)
