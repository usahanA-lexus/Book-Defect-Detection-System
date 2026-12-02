# Dataset inspection

Counts describe files in the inspected export. Annotation rows are from labels paired with image files.
Missing labels need review and may be intentional background images. Empty files contain zero boxes.

## Splits

| Split | Configured | Image files | Readable | Missing images | Label files | Empty labels | Missing labels | Rows | Valid boxes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | Yes | 676 | 676 | 0 | 676 | 38 | 0 | 2268 | 2231 |
| val | Yes | 193 | 193 | 0 | 193 | 7 | 0 | 718 | 710 |
| test | Yes | 92 | 92 | 0 | 92 | 11 | 0 | 295 | 295 |

## Class distribution

[Open the class distribution chart](class_distribution.png). Yellow boxes highlight the class shown in each sample. [View the combined annotation samples](annotation-samples.jpg).

| Class ID | Class | Train | Validation | Test | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | annotations | 275 | 32 | 15 | 322 |
| 1 | barcode | 99 | 24 | 10 | 133 |
| 2 | chip | 320 | 128 | 66 | 514 |
| 3 | crease | 365 | 140 | 86 | 591 |
| 4 | label | 79 | 36 | 8 | 123 |
| 5 | mark | 72 | 12 | 12 | 96 |
| 6 | nick | 98 | 18 | 8 | 124 |
| 7 | spot | 483 | 176 | 32 | 691 |
| 8 | stain | 389 | 109 | 34 | 532 |
| 9 | tear | 51 | 35 | 24 | 110 |

## Resolutions

| Pixels | Images |
| --- | ---: |
| 1200×800 | 452 |
| 1452×3996 | 1 |
| 3024×3684 | 1 |
| 3280×2052 | 1 |
| 3988×2192 | 1 |
| 4000×2252 | 322 |
| 4032×3024 | 183 |

## Annotation and file checks

- Invalid box — 45
- Exact duplicate groups spanning splits — 0
- Valid boxes with unreadable images — 0

See [inspection.json](inspection.json) for affected paths, line numbers, and duplicate groups.
