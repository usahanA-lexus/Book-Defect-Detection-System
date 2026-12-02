# Book Defect Detection System

CS 559 · San Diego State University · Team Error 404

Book Inspection is a local webcam and photo-upload app for finding possible damage on books and comics. The default comic preset found **1 of 8** labeled defects in validation. High-sensitivity TTA found **2 of 8** and made more false alarms. Check the original image even when the app draws no boxes.

## Launch on Windows

Run these commands from the project folder in PowerShell. If the project virtual environment is already set up, run the last command only.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.detect_book_defects book
```

Open [Book Inspection](http://127.0.0.1:8770/) if your browser does not open automatically. The app can run inference on CPU. The evaluation scripts used the project's CUDA environment. [Final C3-r2 checkpoint](reports/final-demo%20as%20of%2012_02_26/c3-r2-best.pt)

## Inspect a book or comic

1. Click **Add book** and enter a title. Add the issue number for comics and use a separate record for each physical copy.
2. Choose a view and use **Start camera** and **Take photo**, or **Import photos** to select several files. Select **Close-up** to inspect a separate detail photo of an edge, corner, or page.
3. Check the preset and confidence, then click **Inspect photo**. Leave **Book boundary** on to filter outside reliable outlines, or save four corners yourself. A book without a reliable outline can still be inspected.
4. Switch between **Original** and **Annotated**. Use **Saved inspection** to compare runs on the same photo and open the saved JPEG or JSON. Zoom if a mark is hard to see.

| Preset | Checkpoint | Cutoff | Inference |
| --- | --- | ---: | --- |
| Comic · Standard (default) | C3-r2 | 0.173405 | Full frame |
| Comic · C2 baseline | C2 | 0.278165 | Full frame |
| Comic · Balanced TTA | C3-r2 | 0.258865162730217 | Full frame with test-time augmentation |
| Comic · High-sensitivity TTA | C3-r2 | 0.17402511090040207 | Full frame with test-time augmentation and uncertain suggestions |
| General books · B2 | B2 | 0.366478 | Tiles with full-frame fallback |

The confidence field is adjustable. Each inspection saves its preset, model, cutoff, mode, and predictions. At the preset cutoff with the boundary filter enabled, the app shows the original validation counts separately from the current inspection. **Import damage photos** lets you draw boxes directly on the original photo. Press **N** to continue. Photos, annotations, and inspection history are stored locally under `datasets/comic_collection`.

The original eight-class command-line book detector is also available.

```powershell
.\.venv\Scripts\python.exe -m src.detect_book_defects --image "path\to\photo.jpg" --output-dir outputs/reports/book-detection --book-filter
```

## Review or reproduce results

The final report covers the Roboflow baseline, five-class experiment, general-book tiling, comic fine-tuning, sanity test, and C3-r2 preset comparison. It includes the checkpoint, training settings, dataset manifests, and example detections. [Final report](reports/final-demo%20as%20of%2012_02_26/README.md) · [TTA visual comparison](reports/final-demo%20as%20of%2012_02_26/tta-comparison.jpg) · [Experiment log](experiments.md) · [Original Roboflow dataset](https://universe.roboflow.com/damagecriteria/book-defect-detection-jtxgf)

With the archived local dataset snapshots, checkpoints, and original validation photos in place, run the following from the same CUDA environment to rescore the frozen comic validation set. It writes a separate evaluation report without training.

```powershell
.\.venv\Scripts\python.exe -m src.comic_training --revision r2 --evaluate-only
.\.venv\Scripts\python.exe -m src.comic_inference_experiment --tta-presets
```

The TTA rerun writes to `outputs/reports/comic-tta-final/`. The saved metrics and manifests are available for review without the original photos. [Validation metrics](reports/final-demo%20as%20of%2012_02_26/validation-comparison.json) · [TTA matches and metrics](reports/final-demo%20as%20of%2012_02_26/tta-validation.json) · [Frozen recipe manifest](reports/final-demo%20as%20of%2012_02_26/dataset-manifest.json) · [Held-out manifest](reports/final-demo%20as%20of%2012_02_26/held-out-manifest.json)
