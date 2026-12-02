# Comic physical-damage experiments

At 0.05 the isolated diagnostic found 19/22 training defects with direct YOLO and 19/22 with the app route. The comparison below measures transfer to held-out comic issues. C2 met the false-alarm budget with 1/8 labeled defects and 27 false alarms over 30 photos. The result supports a limited demo.

## Training pipeline diagnostic

All 10 training images and 22 labels loaded. At 640 px the shortest projected defect side ranged from 7.5 to 55.0 px. The audit checked that tile labels round-trip to source pixels within 0.0001 px. 0 boxes had no fully containing non-full-frame inference window, so full-image context remains useful.

The temporary B2-initialized detector trained for 100 epochs at 640 px with geometric and color augmentation disabled. The following rows score the exact training images.

| Inference | Confidence | Correct | Missed | False alarms | Recall | mAP@50 |
|---|---:|---:|---:|---:|---:|---:|
| direct | 0.001 | 19/22 | 3 | 317 | 86.4% | 84.81% |
| direct | 0.05 | 19/22 | 3 | 20 | 86.4% | 84.81% |
| direct | 0.25 | 18/22 | 4 | 4 | 81.8% | 84.81% |
| app | 0.001 | 19/22 | 3 | 557 | 86.4% | 77.10% |
| app | 0.05 | 19/22 | 3 | 48 | 86.4% | 77.10% |
| app | 0.25 | 18/22 | 4 | 15 | 81.8% | 77.10% |

Direct inference on those same training photos for the experiment checkpoints.

| Model | Correct at 0.05 | Correct at 0.25 |
|---|---:|---:|
| Original B2 | 0/22 | 0/22 |
| Prior comic pilot | 15/22 | 13/22 |
| C2 | 9/22 | 8/22 |
| C3 | 11/22 | 5/22 |
| Fresh YOLOv8n | 21/22 | 21/22 |

[Actual YOLO training batch 0](../../../models/baseline/comic-controlled-v1/sanity/train_batch0.jpg) · [Training batch 1](../../../models/baseline/comic-controlled-v1/sanity/train_batch1.jpg) · [Coordinate audit](coordinate-audit.json)

## Held-out comic validation

Both recipes used the same three training issues, 179 original B2 views, 18 verified comic negatives, 50 positive comic views from the 10 frozen photographs, and 0 new training close-ups repeated five times each. C2 repeats full photos. C3 keeps one full view per photo and prioritizes verified positive 1024/2048-px native windows for the other views. C3 alone applies scale 0.2 and mild HSV jitter. Both used 45 epochs, batch 8, seed 42, 640-px model input, and no mosaic or mixup. C2 and C3 initialized from original B2. Checkpoint selection within training used Ultralytics best.pt.

All validation runs used the same 30 photos from two held-out issues and eight independently labeled defects from one issue. Inference decoded the original photo bytes with the app's orientation handling. TP uses one-to-one matching at IoU 0.50. No final test photos were used.

| Model | Inference | mAP@50 | mAP@50–95 | Best correct-match confidence | Median model time |
|---|---|---:|---:|---:|---:|
| Original B2 | app | 0.020% | 0.004% | 0.0156 | 35.1 ms |
| Original B2 | full-frame | 0.093% | 0.009% | 0.0135 | 17.7 ms |
| Original B2 | tile-fallback | 0.018% | 0.004% | 0.0156 | 36.5 ms |
| Prior comic pilot | app | 0.024% | 0.002% | 0.0103 | 36.6 ms |
| Prior comic pilot | full-frame | 0.078% | 0.008% | 0.0017 | 11.8 ms |
| Prior comic pilot | tile-fallback | 0.022% | 0.002% | 0.0103 | 41.8 ms |
| C2 | app | 0.093% | 0.009% | 0.4418 | 60.8 ms |
| C2 | full-frame | 0.473% | 0.050% | 0.2837 | 19.0 ms |
| C2 | tile-fallback | 0.090% | 0.009% | 0.4418 | 62.0 ms |
| C3 | app | 0.054% | 0.012% | 0.1729 | 52.4 ms |
| C3 | full-frame | 0.574% | 0.103% | 0.1729 | 15.0 ms |
| C3 | tile-fallback | 0.052% | 0.012% | 0.1729 | 56.8 ms |
| Fresh YOLOv8n | app | 0.454% | 0.052% | 0.1704 | 31.5 ms |
| Fresh YOLOv8n | full-frame | 0.327% | 0.052% | 0.0220 | 12.6 ms |
| Fresh YOLOv8n | tile-fallback | 0.334% | 0.039% | 0.1704 | 33.8 ms |

App uses outlined tiles when a reliable boundary exists and full-frame fallback otherwise. Full-frame scores one view per photo and applies the same reliable boundary when available. Tile fallback applies unfiltered multiscale tiles when no reliable outline exists. Timing excludes loading the photo and resolving the outline.

| Model and inference | Confidence | Correct | Missed | Recall | Precision | False alarms/photo | Cover/page correct | Spine/corner correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original B2 / app | 0.001 | 1/8 | 7 | 12.5% | 0.02% | 165.23 | 1/8 | No targets |
| Original B2 / app | 0.01 | 1/8 | 7 | 12.5% | 0.11% | 29.40 | 1/8 | No targets |
| Original B2 / app | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 12.67 | 0/8 | No targets |
| Original B2 / app | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 8.20 | 0/8 | No targets |
| Original B2 / app | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 4.43 | 0/8 | No targets |
| Original B2 / app | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 1.23 | 0/8 | No targets |
| Original B2 / app | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.53 | 0/8 | No targets |
| Original B2 / full-frame | 0.001 | 1/8 | 7 | 12.5% | 0.11% | 30.47 | 1/8 | No targets |
| Original B2 / full-frame | 0.01 | 1/8 | 7 | 12.5% | 0.58% | 5.70 | 1/8 | No targets |
| Original B2 / full-frame | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 2.47 | 0/8 | No targets |
| Original B2 / full-frame | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 1.77 | 0/8 | No targets |
| Original B2 / full-frame | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 1.07 | 0/8 | No targets |
| Original B2 / full-frame | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.33 | 0/8 | No targets |
| Original B2 / full-frame | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.13 | 0/8 | No targets |
| Original B2 / tile-fallback | 0.001 | 1/8 | 7 | 12.5% | 0.02% | 183.13 | 1/8 | No targets |
| Original B2 / tile-fallback | 0.01 | 1/8 | 7 | 12.5% | 0.10% | 32.37 | 1/8 | No targets |
| Original B2 / tile-fallback | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 13.67 | 0/8 | No targets |
| Original B2 / tile-fallback | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 8.87 | 0/8 | No targets |
| Original B2 / tile-fallback | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 4.77 | 0/8 | No targets |
| Original B2 / tile-fallback | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 1.30 | 0/8 | No targets |
| Original B2 / tile-fallback | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.60 | 0/8 | No targets |
| Prior comic pilot / app | 0.001 | 2/8 | 6 | 25.0% | 0.05% | 144.00 | 2/8 | No targets |
| Prior comic pilot / app | 0.01 | 1/8 | 7 | 12.5% | 0.13% | 26.07 | 1/8 | No targets |
| Prior comic pilot / app | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 10.90 | 0/8 | No targets |
| Prior comic pilot / app | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 6.90 | 0/8 | No targets |
| Prior comic pilot / app | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 3.67 | 0/8 | No targets |
| Prior comic pilot / app | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 1.20 | 0/8 | No targets |
| Prior comic pilot / app | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.70 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.001 | 2/8 | 6 | 25.0% | 0.24% | 27.57 | 2/8 | No targets |
| Prior comic pilot / full-frame | 0.01 | 0/8 | 8 | 0.0% | 0.00% | 4.80 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 1.83 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 1.23 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 0.67 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.20 | 0/8 | No targets |
| Prior comic pilot / full-frame | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.10 | 0/8 | No targets |
| Prior comic pilot / tile-fallback | 0.001 | 2/8 | 6 | 25.0% | 0.04% | 156.57 | 2/8 | No targets |
| Prior comic pilot / tile-fallback | 0.01 | 1/8 | 7 | 12.5% | 0.12% | 28.27 | 1/8 | No targets |
| Prior comic pilot / tile-fallback | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 11.87 | 0/8 | No targets |
| Prior comic pilot / tile-fallback | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 7.43 | 0/8 | No targets |
| Prior comic pilot / tile-fallback | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 3.93 | 0/8 | No targets |
| Prior comic pilot / tile-fallback | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 1.30 | 0/8 | No targets |
| Prior comic pilot / tile-fallback | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.73 | 0/8 | No targets |
| C2 / app | 0.001 | 2/8 | 6 | 25.0% | 0.02% | 284.70 | 2/8 | No targets |
| C2 / app | 0.01 | 1/8 | 7 | 12.5% | 0.02% | 191.37 | 1/8 | No targets |
| C2 / app | 0.03 | 1/8 | 7 | 12.5% | 0.03% | 117.03 | 1/8 | No targets |
| C2 / app | 0.05 | 1/8 | 7 | 12.5% | 0.05% | 72.87 | 1/8 | No targets |
| C2 / app | 0.1 | 1/8 | 7 | 12.5% | 0.10% | 33.23 | 1/8 | No targets |
| C2 / app | 0.25 | 1/8 | 7 | 12.5% | 0.30% | 10.90 | 1/8 | No targets |
| C2 / app | 0.366478 | 1/8 | 7 | 12.5% | 0.50% | 6.67 | 1/8 | No targets |
| C2 / full-frame | 0.001 | 2/8 | 6 | 25.0% | 0.03% | 242.20 | 2/8 | No targets |
| C2 / full-frame | 0.01 | 1/8 | 7 | 12.5% | 0.07% | 50.87 | 1/8 | No targets |
| C2 / full-frame | 0.03 | 1/8 | 7 | 12.5% | 0.19% | 17.80 | 1/8 | No targets |
| C2 / full-frame | 0.05 | 1/8 | 7 | 12.5% | 0.32% | 10.53 | 1/8 | No targets |
| C2 / full-frame | 0.1 | 1/8 | 7 | 12.5% | 0.70% | 4.73 | 1/8 | No targets |
| C2 / full-frame | 0.25 | 1/8 | 7 | 12.5% | 3.03% | 1.07 | 1/8 | No targets |
| C2 / full-frame | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.53 | 0/8 | No targets |
| C2 / tile-fallback | 0.001 | 2/8 | 6 | 25.0% | 0.02% | 299.93 | 2/8 | No targets |
| C2 / tile-fallback | 0.01 | 1/8 | 7 | 12.5% | 0.02% | 210.30 | 1/8 | No targets |
| C2 / tile-fallback | 0.03 | 1/8 | 7 | 12.5% | 0.03% | 123.40 | 1/8 | No targets |
| C2 / tile-fallback | 0.05 | 1/8 | 7 | 12.5% | 0.04% | 76.23 | 1/8 | No targets |
| C2 / tile-fallback | 0.1 | 1/8 | 7 | 12.5% | 0.10% | 34.63 | 1/8 | No targets |
| C2 / tile-fallback | 0.25 | 1/8 | 7 | 12.5% | 0.30% | 11.20 | 1/8 | No targets |
| C2 / tile-fallback | 0.366478 | 1/8 | 7 | 12.5% | 0.49% | 6.83 | 1/8 | No targets |
| C3 / app | 0.001 | 3/8 | 5 | 37.5% | 0.04% | 280.53 | 3/8 | No targets |
| C3 / app | 0.01 | 3/8 | 5 | 37.5% | 0.05% | 181.77 | 3/8 | No targets |
| C3 / app | 0.03 | 3/8 | 5 | 37.5% | 0.08% | 131.67 | 3/8 | No targets |
| C3 / app | 0.05 | 3/8 | 5 | 37.5% | 0.10% | 100.53 | 3/8 | No targets |
| C3 / app | 0.1 | 1/8 | 7 | 12.5% | 0.07% | 45.53 | 1/8 | No targets |
| C3 / app | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 7.73 | 0/8 | No targets |
| C3 / app | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 1.73 | 0/8 | No targets |
| C3 / full-frame | 0.001 | 3/8 | 5 | 37.5% | 0.04% | 230.53 | 3/8 | No targets |
| C3 / full-frame | 0.01 | 2/8 | 6 | 25.0% | 0.17% | 38.47 | 2/8 | No targets |
| C3 / full-frame | 0.03 | 2/8 | 6 | 25.0% | 0.53% | 12.40 | 2/8 | No targets |
| C3 / full-frame | 0.05 | 2/8 | 6 | 25.0% | 1.02% | 6.50 | 2/8 | No targets |
| C3 / full-frame | 0.1 | 1/8 | 7 | 12.5% | 1.30% | 2.53 | 1/8 | No targets |
| C3 / full-frame | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.33 | 0/8 | No targets |
| C3 / full-frame | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.07 | 0/8 | No targets |
| C3 / tile-fallback | 0.001 | 3/8 | 5 | 37.5% | 0.03% | 290.63 | 3/8 | No targets |
| C3 / tile-fallback | 0.01 | 3/8 | 5 | 37.5% | 0.05% | 204.07 | 3/8 | No targets |
| C3 / tile-fallback | 0.03 | 3/8 | 5 | 37.5% | 0.07% | 141.90 | 3/8 | No targets |
| C3 / tile-fallback | 0.05 | 3/8 | 5 | 37.5% | 0.09% | 106.67 | 3/8 | No targets |
| C3 / tile-fallback | 0.1 | 1/8 | 7 | 12.5% | 0.07% | 47.57 | 1/8 | No targets |
| C3 / tile-fallback | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 8.03 | 0/8 | No targets |
| C3 / tile-fallback | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 1.73 | 0/8 | No targets |
| Fresh YOLOv8n / app | 0.001 | 3/8 | 5 | 37.5% | 0.05% | 202.27 | 3/8 | No targets |
| Fresh YOLOv8n / app | 0.01 | 3/8 | 5 | 37.5% | 0.15% | 66.67 | 3/8 | No targets |
| Fresh YOLOv8n / app | 0.03 | 1/8 | 7 | 12.5% | 0.17% | 19.93 | 1/8 | No targets |
| Fresh YOLOv8n / app | 0.05 | 1/8 | 7 | 12.5% | 0.32% | 10.30 | 1/8 | No targets |
| Fresh YOLOv8n / app | 0.1 | 1/8 | 7 | 12.5% | 1.02% | 3.23 | 1/8 | No targets |
| Fresh YOLOv8n / app | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.47 | 0/8 | No targets |
| Fresh YOLOv8n / app | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.20 | 0/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.001 | 3/8 | 5 | 37.5% | 0.18% | 54.37 | 3/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.01 | 2/8 | 6 | 25.0% | 1.08% | 6.10 | 2/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.03 | 0/8 | 8 | 0.0% | 0.00% | 2.07 | 0/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.05 | 0/8 | 8 | 0.0% | 0.00% | 0.87 | 0/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.1 | 0/8 | 8 | 0.0% | 0.00% | 0.27 | 0/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.07 | 0/8 | No targets |
| Fresh YOLOv8n / full-frame | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.07 | 0/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.001 | 3/8 | 5 | 37.5% | 0.04% | 227.27 | 3/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.01 | 3/8 | 5 | 37.5% | 0.13% | 74.50 | 3/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.03 | 1/8 | 7 | 12.5% | 0.15% | 22.83 | 1/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.05 | 1/8 | 7 | 12.5% | 0.28% | 12.07 | 1/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.1 | 1/8 | 7 | 12.5% | 0.78% | 4.23 | 1/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.25 | 0/8 | 8 | 0.0% | 0.00% | 0.77 | 0/8 | No targets |
| Fresh YOLOv8n / tile-fallback | 0.366478 | 0/8 | 8 | 0.0% | 0.00% | 0.27 | 0/8 | No targets |

| Model and inference | Cover/page mean | Spine/corner mean | False alarms on clean photos at 0.25 | Confirmed print matches at 0.25 |
|---|---:|---:|---:|---:|
| Original B2 / app | 68.3 ms (25 photos) | 53.8 ms (5 photos) | 23 | 7 |
| Original B2 / full-frame | 18.3 ms (25 photos) | 15.8 ms (5 photos) | 3 | 5 |
| Original B2 / tile-fallback | 69.7 ms (25 photos) | 57.5 ms (5 photos) | 25 | 8 |
| Prior comic pilot / app | 80.7 ms (25 photos) | 70.8 ms (5 photos) | 31 | 0 |
| Prior comic pilot / full-frame | 12.6 ms (25 photos) | 11.6 ms (5 photos) | 5 | 0 |
| Prior comic pilot / tile-fallback | 78.2 ms (25 photos) | 68.8 ms (5 photos) | 34 | 0 |
| C2 / app | 108.5 ms (25 photos) | 86.5 ms (5 photos) | 307 | 0 |
| C2 / full-frame | 23.8 ms (25 photos) | 16.3 ms (5 photos) | 24 | 0 |
| C2 / tile-fallback | 109.4 ms (25 photos) | 90.7 ms (5 photos) | 316 | 0 |
| C3 / app | 109.0 ms (25 photos) | 85.7 ms (5 photos) | 218 | 0 |
| C3 / full-frame | 15.0 ms (25 photos) | 13.6 ms (5 photos) | 10 | 0 |
| C3 / tile-fallback | 112.2 ms (25 photos) | 90.6 ms (5 photos) | 227 | 0 |
| Fresh YOLOv8n / app | 73.1 ms (25 photos) | 66.9 ms (5 photos) | 11 | 0 |
| Fresh YOLOv8n / full-frame | 12.9 ms (25 photos) | 11.9 ms (5 photos) | 1 | 0 |
| Fresh YOLOv8n / tile-fallback | 75.4 ms (25 photos) | 71.1 ms (5 photos) | 20 | 0 |

View groups use the saved photo type. The dataset has a single physical-damage label. Print attribution requires at least 0.50 IoU with a region individually marked as printed art or lettering. This count covers the tagged regions only. Each matched defect changes held-out recall by 12.5 percentage points.

## Deployment

The selection rule maximizes matched defects with at most one false alarm per photo on average. Ties favor fewer false alarms, then higher AP. Threshold and route selection use this validation set, so these scores are exploratory.

Selected C2 with full-frame at confidence 0.278165. It found 1/8 defects with 27 false alarms over 30 photos (3.6% precision). This is the default for new app sessions.

The highest-F1 new checkpoint was C2 using full-frame at 0.278165. It found 1/8 defects with 27 false alarms. The standard app launch loads the pinned C2 demo directly. Use explicit checkpoint options to try another model.

The comparison sheet shows original B2 and C2 using full-frame at confidence 0.278165.
The detail sheet zooms in on all eight labeled defects and shows matched candidates down to 0.001.

[Side-by-side examples](examples.jpg) · [All eight defect close-ups](damage-detail.jpg) · [Precision-recall curves](precision-recall.png) · [Machine-readable comparison](comparison.json)

- C2 trained in 5.9 minutes with 2.32 GiB peak reserved memory. [Training curves](../../../models/baseline/comic-controlled-v1/c2/results.png) · [Run settings](../../../models/baseline/comic-controlled-v1/c2/run.json).
- C3 trained in 6.2 minutes with 2.38 GiB peak reserved memory. [Training curves](../../../models/baseline/comic-controlled-v1/c3/results.png) · [Run settings](../../../models/baseline/comic-controlled-v1/c3/run.json).
- Fresh YOLOv8n trained in 6.5 minutes with 2.32 GiB peak reserved memory. [Training curves](../../../models/baseline/comic-controlled-v1/fresh/results.png) · [Run settings](../../../models/baseline/comic-controlled-v1/fresh/run.json).
