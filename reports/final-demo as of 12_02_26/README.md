# Final experiment report

Book Inspection proposes bounding boxes for physical damage on books and comics. The comic demo uses **C3-r2 with full-frame inference at confidence 0.173405**. On the held-out comic validation set it found **1 of 8 labeled defects** and produced **19 false positives across 30 photos**. The app is a working prototype with low recall. Inspect the original photo even when the model draws zero boxes.

## Experiment progression

Precision and recall in the table use the stated confidence threshold and one-to-one box matches at IoU 0.50. mAP uses the ranked predictions across confidence thresholds. The rows use different datasets and label definitions where indicated.

| Experiment and evaluation set | Cutoff | Correct / labeled | False positives | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model A, eight classes, 92 Roboflow test images | 0.25 | 6 / 277 | 38 | 13.64% | 2.17% | 2.66% | 0.91% |
| Expanded eight-class predictions remapped to five, 30 book validation photos | 0.25 | 3 / 98 | 3 | 50.00% | 3.06% | 8.37% | 3.46% |
| Five-class model, same 30 book validation photos | 0.25 | 4 / 98 | 11 | 26.67% | 4.08% | 9.00% | 4.30% |
| B1, full-frame physical damage, 30 book validation photos | 0.25 | 0 / 91 | 12 | 0.00% | 0.00% | 0.26% | 0.13% |
| B2, tiled physical damage, same 30 book validation photos | 0.25 | 4 / 91 | 100 | 3.85% | 4.40% | 0.54% | 0.10% |
| C2, full-frame, 30 comic validation photos | 0.278165 | 1 / 8 | 27 | 3.57% | 12.50% | 0.47% | 0.05% |
| **C3-r2, full-frame, same comic validation photos** | **0.173405** | **1 / 8** | **19** | **5.00%** | **12.50%** | **1.75%** | **0.35%** |
| C3-r2, historical full-frame low cutoff, same comic validation photos | 0.05 | 2 / 8 | 74 | 2.63% | 25.00% | 1.75% | 0.35% |
| C3-r2, Balanced TTA, same comic validation photos | 0.258865162730217 | 1 / 8 | 13 | 7.14% | 12.50% | 3.13% | 0.84% |
| C3-r2, High-sensitivity TTA, same comic validation photos | 0.17402511090040207 | 2 / 8 | 31 | 6.06% | 25.00% | 3.13% | 0.84% |

- **Eight-class baseline.** The prepared Roboflow export contained 676 train, 193 validation, and 92 test images. The 676 train files represented 357 named source photos. The diagnostic found displaced boxes in aligned exports and poor transfer from training images to validation, with mAP@50 falling from 57.4% to 2.46%. At 640 px the baseline missed all 34 test defects with a short side below 16 px, even at confidence 0.001. [Experiment log](../../experiments.md)
- **Five-class experiment.** We merged chips, nicks, and tears into material damage, and spots and stains into discoloration. We retained annotations, crease, and mark separately. The five-class model improved aggregate mAP on 30 validation photos but found only **1 of 91** physical-damage regions at 0.25. Reader-added markings accounted for much of its stronger performance.
- **General-book tiling.** B2 used overlapping 1024- and 2048-pixel windows plus full-image context. It recovered 31 of 91 labels at the low cutoff of 0.001, compared with 10 for B1. Tiling also generated many more false positives. The general-book B2 preset retains boundary filtering and a full-frame fallback when an outline is unavailable. [B1/B2 report](../../outputs/reports/physical-b1-b2/report.md)
- **Comic adaptation.** The first pilot added 10 manually labeled comic photos with 22 damage boxes and 18 verified clean crops. It found up to 3 of 8 held-out defects at confidence 0.001 in the original pilot and none at 0.05. The revised recipes each used 441 training views, including 37 new damage photos and 9 explicitly confirmed clean photos. C3-r2 used damage-focused crops, full-image context, and mild augmentation for 45 epochs with batch 8, seed 42, and 640 px inputs. The final model uses one physical-damage class. [Comic pilot](../../outputs/reports/comic-pilot-v1/report.md) · [C3-r2 training settings](c3-r2-run.json)
- **Sanity test.** A separate run on the original 10 labeled comic photos found 19 of the 22 defects at 0.05 through both the direct YOLO and app routes. This test used its training images to verify label loading and coordinates. [Training batch example](../../models/baseline/comic-controlled-v1/sanity/train_batch0.jpg) · [Validation comparison](validation-comparison.json)

## Final comparison and examples

C3-r2 and C2 found different defects on the same interior-page photo. C3-r2 made eight fewer false positives at its selected cutoff. At the C2 cutoff of 0.278165, full-frame C3-r2 produced eight false positives and missed all eight defects.

C3-r2 matched the right-edge label in the first row and missed both bottom-page labels in the third row. C2 flagged printed cover art in the final row, a photo marked clean. C3-r2 also flagged a narrow edge on a clean page in the second row. The close-ups show how model boxes line up with labels at lower scores. [Side-by-side examples](demo-cutoff-examples.jpg) · [All eight labeled defects](damage-detail.jpg) · [Precision–recall plot](precision-recall.png)

Printed lettering, halftones, and artwork can look like stains or marks in small image patches. Wear and damage can also sit directly on printed areas. The clean examples help represent undamaged printing, and the validation results still show frequent false alarms. The two validation comics were kept out of training. All eight labeled defects came from a single one of those issues, so one success changes recall by 12.5 percentage points. The demo cutoff was selected on that validation set. 

### Verified TTA presets

We reran the same C3-r2 checkpoint on all 30 frozen comic validation photos with 640 px full-frame inputs, the existing boundary rules, and one-to-one matching at IoU ≥ 0.50. Any confidence in **(0.17362482845783234, 0.1744253933429718]** reproduced **2 correct detections and 31 false positives** in this run. The upper endpoint is the lower-scoring correct box. The app uses **0.17402511090040207**, the midpoint of the interval. High-sensitivity TTA exceeds the original 30-false-positive budget by one and misses six of eight labeled defects. Balanced TTA stays within the budget. Both presets are selectable. The default stays at standard C3-r2, 0.173405.

| Preset | Matched labels | False positives per photo | Median inference per photo |
| --- | --- | ---: | ---: |
| Standard C3-r2 | D05 | 0.63 | 11.6 ms |
| Balanced TTA | D04 | 0.43 | 24.5 ms |
| High-sensitivity TTA | D04, D05 | 1.03 | 24.5 ms |

Both matches are on the same interior-page photograph of *Detective Comics* #554. **D04**, the additional match over Standard, overlaps a visible dimple and disturbed fibers in the unprinted lower margin (IoU **0.7049**). **D05** overlaps a separate, visible damaged spot near the right page edge (IoU **0.5142**). Their prediction boxes have **0.0000** mutual IoU. The red box near D05 in the comparison is a separate unmatched prediction that counts toward false positives. D03 on the same page was missed by all three presets. These are validation results from one issue with labeled damage. [Three-way visual comparison](tta-comparison.jpg) · [Exact confidence, boxes, and matches](tta-validation.json)

### Qualitative application check

We used a cover, interior page, and corner photo from the brand-new *Batman/Superman: World's Finest* #54. The issue was outside training, validation, and preset selection. Its photos had already been used for an earlier app check with Standard. Across these three photos, Standard drew one box, Balanced TTA drew zero, and High-sensitivity TTA drew two. The high-sensitivity boxes covered printed artwork on the cover and interior. Without independent box annotations, these are qualitative observations. The cutoffs were kept fixed.

A browser check with a synthetic webcam verified issue grouping, capture, automatic inspection, batch upload, photo orientation, confidence changes, and saved JPEG and JSON results. The qualitative runs also checked that all returned box coordinates were within the displayed original photo and that the saved JPEGs matched the original dimensions.

## External candidate photos

We tested 25 available images from a 27-row candidate list. The two unavailable HipComic photos returned HTTP 404. C3-r2 ran once per image in full-frame close-up mode at the fixed demo cutoff of 0.173405. It drew 15 boxes across 8 images and drew zero boxes on 17 images. The candidate descriptions include composites and reader-added writing. Bounding-box ground truth was unavailable, so these counts describe model output.

Two overlapping boxes covered visible missing paper in a Star Wars corner close-up. Another photo of the same copy showed a visible edge split and received zero boxes. On a tape example, a broad box covered much of the printed advertisement. These cases show that the detector can flag conspicuous damage and still struggle to localize less prominent defects. Downloaded images and annotated copies are kept in the local test folder because reuse rights were unverified. [KD Comics defect examples](https://www.kdcomics.com/common-defects)

## Preserved artifacts

- [C3-r2 checkpoint](c3-r2-best.pt) · [Training configuration](c3-r2-run.json) · [Epoch results](c3-r2-epochs.csv)
- [Frozen training recipe manifest](dataset-manifest.json) · [Held-out manifest](held-out-manifest.json) · [Validation metrics](validation-comparison.json)
- [Launch and reproduce results](../../README.md)
