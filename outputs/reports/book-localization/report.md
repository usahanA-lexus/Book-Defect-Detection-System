# Book boundary pilot for Model A

**Keep full-frame inference and try the confirmed book boundary as an optional prediction filter.** In this pilot it removed 296 false detections at confidence 0.001 and one at confidence 0.25 while keeping every correct detection. Cropping the image also removed background errors, but the checkpoint missed more real defects. Keep original images for A1 and A2. [Raw scores](comparison/results.json)

## Photos and scoring

The pilot used nine user-approved photos from `train-01` with 33 labeled defects. The labels were reviewed before this experiment. I selected one book cover or page per photo using the visible boundaries. The sample included glare, tilted covers, a page with highlighting, and a cover with no target boxes. These images came from Model A’s training split. The results measure changes on this small sample, and held-out performance remains unmeasured. [Reviewed photo IDs and corners](pilot-corners.json)

Both model passes used the original Model A checkpoint, 640 px input, and NMS IoU 0.70. I tested the original photo, a crop with a small edge margin and neutral fill outside the buffered book outline, and that same crop with boundary filtering. Perspective correction was available and omitted in the inference comparison. I also applied the boundary filter directly to the original predictions as a separate check. Every condition uses the same 33 ground-truth boxes. Predicted polygons were mapped to original coordinates and matched once per label, using the correct class and at least 0.50 intersection-over-union. Confidence was applied to the same prediction runs at both cutoffs. [Original comparison implementation](https://github.com/usahanA-lexus/Book-Defect-Detection-System/blob/fad0835/src/compare_book_regions.py)

## Detection results

| Confidence | Input and filtering | Correct | False positives | Missed defects | Precision | Recall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.001 | Original | 23 | 1,264 | 10 | 1.79% | 69.70% |
| 0.001 | Cropped | 21 | 1,001 | 12 | 2.05% | 63.64% |
| 0.001 | Cropped plus boundary filter | 21 | 975 | 12 | 2.11% | 63.64% |
| 0.001 | Original plus boundary filter | 23 | 968 | 10 | 2.32% | 69.70% |
| 0.25 | Original | 7 | 6 | 26 | 53.85% | 21.21% |
| 0.25 | Cropped | 3 | 2 | 30 | 60.00% | 9.09% |
| 0.25 | Cropped plus boundary filter | 3 | 2 | 30 | 60.00% | 9.09% |
| 0.25 | Original plus boundary filter | 7 | 5 | 26 | 58.33% | 21.21% |

At confidence 0.001, 296 initial false detections failed the buffered book-boundary check. Cropping reduced that count to 26 and filtering the crop removed those 26 without costing another match. Most weak errors were still close to or on the book after the filter. The practical result at 0.25 is based on just one background false positive, so it needs confirmation on the corrected held-out split. [Per-photo scores](comparison/results.json)

- **Cover `87`.** The original produced a false crease at 0.29 on the surface just to the right of the book. Both crop conditions removed it. [Cover comparison](comparison/87-conf-0.25.jpg)
- **Page `148`.** The original found reader-added highlighting at 0.98. The crop kept the highlighted lines in view, but the checkpoint missed the label at 0.25 on the cropped image. This lost detection explains part of the crop’s lower recall. [Page comparison](comparison/148-conf-0.25.jpg)
- **Cover `220`.** Cropping reduced false detections at 0.001 from 295 to 183. Boundary filtering removed one more, and all three conditions matched five of the ten approved defects. The first 12 predictions are displayed per panel. [Low-confidence crop comparison](comparison/220-conf-0.001.jpg)

## Boundary detection and label safety

The simple OpenCV method uses Canny edges, contours, and evidence along all four sides. It offered an outline on four of the nine photographs. Compared with the confirmed corner outlines, these overlapped by 92.8% to 98.3% IoU. The other five needed manual corners. The program always asks for explicit confirmation, including when an automatic outline is available. [Automatic and manual cover outline](comparison/176-boundary.jpg) · [Manual-only page outline](comparison/148-boundary.jpg)

The crop keeps a buffer of 3.5% of the shorter book span. The filter keeps predictions centered on the book and predictions with at least 35% overlap with the buffered region. For a crop export, YOLO coordinates are recomputed after cropping, optional straightening, or resizing. All 33 labels in this pilot retained enough area for export, and 12 partial boxes were flagged for closer review. The tool writes new labels and a crop record without editing the source labels. [Crop and mask implementation](../../../src/book_region.py)

## Training decision

Use whole photos for A1 and A2 so the comparison still measures training resolution on the same source images. Evaluate the optional full-frame boundary filter on the independently reviewed validation set and check recall for edge defects and reader-added annotations. A separate matched training experiment with reviewed cropped labels could later test whether training on crops helps. This pilot used inference with the existing checkpoint.
