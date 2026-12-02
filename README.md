# Book Defect Detection System

CS 559 at San Diego State University · Team Error 404 · Alexus Aguirre Arias and Itali Pizarro Valentin

This project trains YOLOv8n to draw boxes around visible damage in photos of books and comics. Each box has a label, such as `crease` or `tear`.

## Book Inspection

From the project folder, launch the local Book Inspection app:

```powershell
.\.venv\Scripts\python.exe -m src.detect_book_defects book
```

Add a book or comic, start your camera, and allow camera access in the browser. The capture sequence goes from cover to back cover, spine, corners, and interior pages. **Take photo** saves the current view. Enable **Hands-free capture** to save a still, well-lit frame after you change the view. The app advances the view and queues an inspection after saving. You can also select a view and batch import photos from disk.

The standard launch loads **C2 physical damage** in **full-frame** mode at **0.278165**. C2 was evaluated on the held-out comic photos. The app shows the model, route, and default confidence next to the editable confidence field. Alternate checkpoints require an explicit `--weights` path. You can change the cutoff and inspect again without retraining. The optional boundary filter uses a reliable cover outline or corners you save. Each book record, original photo, and inspection is saved locally under `datasets/comic_collection`.

In **Annotated**, use the four feedback buttons on the highlighted prediction. **False alarm: printed artwork/text** confirms only the area inside that box. **Mark whole photo damage-free** is a separate confirmation. The app creates empty YOLO labels for verified clean crops and saves physical damage and reader-added annotations separately.

The derived crops and manifests are under `datasets/comic_collection/.feedback_examples`, grouped by physical issue and photo. Small or conflicting crops are skipped. Feedback updates replace superseded examples. The manifests identify candidate data for a later issue-grouped experiment.

Use **+** and **−** to zoom into a photo. Choose **Draw damage or annotation**, select the type, and drag a box on the image. **Delete photo** moves the photo, inspections, and derived crops to the local Trash. **Undo delete** restores the most recent photo deleted in the current session.

Select a book or comic and click **Import damage photos** to add a batch. The first new photo opens ready to draw. Drag each box to save it immediately, then press **N** for the next photo or **P** for the previous one. For webcam photos, turn on **Training close-up** before capturing. For comic training photos, include the title and issue number for split checks. The app keeps the full-resolution originals and uses your drawn boxes as the locations of the training defects.

To run the comic experiments with an updated snapshot, use `python -m src.comic_training --revision r2` from the virtual environment. The existing runs and frozen validation photos stay in place. [Comic diagnostics and comparison](outputs/reports/comic-controlled-v1/report.md) ? [C2 demo checkpoint](models/baseline/comic-controlled-v1/c2/weights/best.pt)

## 1. Set up Python on Windows

Open this project folder in VS Code, then open a **PowerShell** terminal. Run the commands from the folder that contains `README.md` and `config.yaml`.

Use **64-bit Python 3.12**. The `.venv` folder holds the Python packages for this project.

~~~powershell
# Create the project’s Python environment. Run this once.
py -3.12 -m venv .venv
~~~

If the launcher cannot find Python 3.12, use the path to your installed interpreter. This example uses the usual per-user Windows location.

~~~powershell
# Find python.exe under your Windows user folder.
$python312 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'

# Use that Python installation to create the same .venv folder.
& $python312 -m venv .venv
~~~

~~~powershell
# Install PyTorch with GPU support for a compatible NVIDIA card.
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0" "torchvision==0.26.0"

# Install the rest of the packages listed in requirements.txt.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Check that the installed packages work together.
.\.venv\Scripts\python.exe -m pip check

# True means PyTorch can use the NVIDIA GPU.
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
~~~

For a CPU-only computer, use `https://download.pytorch.org/whl/cpu` as the `--index-url` in the PyTorch install command. The training script selects the CPU when CUDA is unavailable.

## 2. Get the public book dataset

The original Roboflow project lists **961 images** and shows a **Public Domain** designation. Keep the attribution files that come with the ZIP and cite the original project in your report. [Book Defect Detection on Roboflow Universe](https://universe.roboflow.com/damagecriteria/book-defect-detection-jtxgf)

1. Open the original project in Roboflow, sign in, and click **Fork Dataset**. A fork is a copy in your Roboflow workspace.
2. Open the fork and go to **Versions → New Version**. Keep the existing training, validation, and test split. Leave **Preprocessing** and **Augmentation** empty to preserve the source images.
3. Click **Create**. When the version is ready, choose **Download Dataset → YOLOv8 → Download ZIP**. Save the file in Downloads. [Roboflow version instructions](https://docs.roboflow.com/datasets/versions/dataset-versions/create-a-dataset-version.md)

### Import the ZIP and check the labels

~~~powershell
# Put the full path to the ZIP in a variable. Change the filename if yours differs.
$bookDefectZip = "$env:USERPROFILE\Downloads\Book Defect Detection.v1i.yolov8.zip"

# Import the ZIP. The script prints the folder path after "Imported dataset".
.\.venv\Scripts\python.exe -m src.dataset_utils import-zip --zip $bookDefectZip

# Use the folder printed by import. This is the path for our current export.
$bookDefectDataset = 'datasets\raw\Book-Defect-Detection.v1i.yolov8'

# Check the images and boxes. The script prints where it saved the report.
.\.venv\Scripts\python.exe -m src.dataset_utils inspect --dataset $bookDefectDataset
~~~

You can also assign the full ZIP path directly in quotes. Once imported, reuse the existing folder for inspection.

Open `inspection.md` in the printed report folder under `outputs/reports`. It shows the number of images and boxes, the labels in each split, image sizes, and problems to review. The folder also contains a class chart and pictures with boxes drawn on them.

A **label file** tells the model where the damage is. An empty label file means the image has no labeled damage. A missing file needs a check to confirm whether the photo is a background example or its labels are missing.

## 3. Prepare the dataset for training

The imported ZIP and extracted files are saved under `datasets/raw`. Preprocessing creates a separate training copy under `datasets/processed/baseline`.

~~~powershell
# Prepare the book export using the import path in config.yaml.
# This creates data.yaml, the box files, and previews.
.\.venv\Scripts\python.exe -m src.preprocess

# For a different import folder, use the path from step 2.
# .\.venv\Scripts\python.exe -m src.preprocess --source $bookDefectDataset
~~~

The script keeps the image proportions and the original split. It removes `barcode` and `label`, fixes boxes that extend slightly past an edge, and turns polygon outlines into rectangles. The eight retained classes are `annotations`, `chip`, `crease`, `mark`, `nick`, `spot`, `stain`, and `tear`.

The dataset is divided into three groups.

| Split | What it does | Images in Model A |
| --- | --- | ---: |
| Training | The model learns from these images and boxes. | 676 |
| Validation | The training script checks progress and picks the best checkpoint. | 193 |
| Test | We score the finished model on these held-out images. | 92 |

## 4. Train Model A

On a fresh setup, download the pretrained YOLOv8n weights and save the file as `models/baseline/pretrained/yolov8n.pt`. These weights give the model a starting point. [Download the official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt)

~~~powershell
# Run one quick practice epoch on a small set of images.
# This checks that the dataset, model, and GPU or CPU can run together.
.\.venv\Scripts\python.exe -m src.train --smoke

# Run the full Model A training after the smoke test passes.
# One epoch means one pass through the training images.
.\.venv\Scripts\python.exe -m src.train --epochs 50
~~~

The full run took about **22 minutes** on the project’s RTX 3080. Open `results.png` to see the training curves. The best **checkpoint**, a saved copy of the model, is in the run’s `weights/best.pt` file. The original Model A checkpoint is `models/baseline/baseline/weights/best.pt`. Later runs may get a numbered folder, such as `baseline2`.

The default settings are in [config.yaml](config.yaml). Use `--dataset` to select a different `data.yaml`, `--weights` to select starting weights, or `--device cpu` to train on the CPU. Use `--imgsz`, `--batch`, `--seed`, and `--output-dir` to change the image size, batch size, random seed, and save folder.

## 5. Check how well the model works

~~~powershell
# Score the original Model A checkpoint on the 92 held-out test images.
.\.venv\Scripts\python.exe -m src.evaluate
~~~

The script prints a folder under `outputs/reports`. Open these files to read the results.

- `evaluation.json` has the overall scores.
- `per_class.csv` shows which defects the model finds well and which it misses.
- `confusion_matrix.png` shows true labels in the columns and model predictions in the rows. The bottom `background` row shows labeled damage the model missed.
- `per_image_errors.csv` shows false detections and missed defects by filename. The default confidence cutoff is `0.001`, so the report includes weak detections.

**Precision** tells you how often the model’s detections are correct. **Recall** tells you how much of the labeled damage it finds. **mAP** summarizes how well it detects and locates damage across confidence levels.

~~~powershell
# Try a higher confidence cutoff and save it in a separate report folder.
.\.venv\Scripts\python.exe -m src.evaluate --conf 0.25 --output-dir outputs/reports/confidence-comparison/model-a-025
~~~

For another run, use `--weights` to point to that run’s `best.pt`. To score validation images, pass `--split val`. For a fair comparison, use the same dataset, split, and image size for both checkpoints and give each one its own `--output-dir`.

## Expand training with external data

Keep `baseline_curated_v1` as the reference dataset. With the audited WXQ v3 and UsedBook v1 exports extracted under `datasets/raw/roboflow-external-audit/`, run the automated expansion and validation comparison:

```powershell
.\.venv\Scripts\python.exe -m src.expand_dataset
```

Add `--prepare-only` to build and audit the new dataset without training. The audit lists each exclusion. The experiment uses the original 30 validation photos and saves results under `outputs/reports/expanded-v1`.

Add `--five-class` to run the separate taxonomy experiment on the same expanded training photos. It scores both models on the mapped validation labels and saves the comparison under `outputs/reports/expanded-five-v1`.

## Compare physical damage at full frame and in tiles

Run the one-class experiment on the expanded photos and the original validation boxes:

```powershell
.\.venv\Scripts\python.exe -m src.physical_damage
```

Use `--prepare-only` to verify the two derived datasets without training. B1 uses full images. B2 uses overlapping crops with larger context views for long defects. The validation comparison restores tile detections to the source coordinates and saves results under `outputs/reports/physical-b1-b2`.

The historical B3 boundary-filtering results remain in `outputs/reports/physical-b3`. The frozen general-book datasets remain available for reproducing their original experiments.

## Detect defects on the full photo

Use a new output folder. Add `--book-filter` to verify a book outline before filtering predictions.

```powershell
.\.venv\Scripts\python.exe -m src.detect_book_defects --image "path\to\photo.jpg" --output-dir outputs/reports/book-detection --book-filter
```

If a yellow outline fits the visible book, press **A**. Otherwise click the four corners and press **Enter**. **R** clears your clicks. **Esc** runs the original full-frame detection. The tool always saves `original-detections.jpg`. A confirmed selection also produces `book-boundary.jpg` and `filtered-detections.jpg`, both at the original photo dimensions. Cyan shows the accepted outline, and the green line shows the edge buffer. `predictions.json` records which predictions the filter kept.

To try the filter with A2, add `--weights models/baseline/curated-a2-960/baseline/weights/best.pt --imgsz 960`. The validation filter comparison accepts the same options.

After the independent validation reviews are approved, score both settings from the same full-frame predictions at 0.001 and 0.25. The command saves each confirmed or skipped corner decision so it can resume. Its results include any lost matches for chips, creases, and tears along the book edge.

```powershell
.\.venv\Scripts\python.exe -m src.detect_book_defects evaluate --select-boundaries --output-dir outputs/reports/book-filter-validation
```

## Try a separate crop experiment

Give the tool a photo and a new output folder. Use `--labels` with the original YOLO label file to save a transformed training copy. `--straighten` corrects perspective and `--size 960` optionally caps the longer side. The crop keeps a margin around the edges and writes `crop.json` with any labels that need another look.

```powershell
.\.venv\Scripts\python.exe -m src.book_region --image "path\to\photo.jpg" --output-dir outputs/reports/book-crop-example
```

If a yellow outline fits the visible book, press **A** to confirm it. Otherwise click the four corners and press **Enter**. Press **R** to clear your clicks or **Esc** to skip. Choose the corners of the visible cover or page and leave the small crop margin for edge damage.

Add `--weights models/baseline/baseline/weights/best.pt` to test cropped inference. Keep the training source photos at full resolution for A1 and A2. See the [localization pilot report](outputs/reports/book-localization/report.md) for results on reviewed photos.

## 6. Collect comic photos for Model B

We’ll start Model B from Model A and train it further using our own annotated comic photos. This is called **fine-tuning**.

1. Start with **10–15 photos** from several comics. Take clear photos of covers, spines, interior pages, and smaller defects. Include some areas without visible damage.
2. Give each physical comic its own ID. For example, use `comic_001_cover.jpg` and `comic_001_spine.jpg` for two photos of the same copy. Keep photos from that comic together in one split.
3. Once the first batch looks good, work toward **100–150 photos**. Label the damage in Roboflow using the same eight classes listed in step 3. Draw tight boxes around visible defects.
4. Reserve some complete comics for testing. After Model B is trained, score **both models on the same held-out comic photos**. Store the annotated YOLOv8 export in `datasets/comic_custom`.

Check the rights for any comic images you plan to share publicly, including covers and interior pages.

## Where the files go

| Folder or file | What you’ll find there |
| --- | --- |
| `datasets/raw/` | Original Roboflow ZIP and extracted files |
| `datasets/processed/` | Training-ready book data and the reviewed copy |
| `datasets/comic_custom/` | Our comic dataset |
| `models/baseline/` | Saved Model A checkpoints and training plots |
| `outputs/reports/` | Inspection and evaluation results |
| `src/` | Python scripts for importing, preparing, training, and evaluating |
| `experiments.md` | Run settings and results |

## Optional Roboflow API download

For a generated version, find a private key under **Workspace Settings → API Keys**. Replace the workspace, project, and version in the command with your fork’s details. [Roboflow API key instructions](https://docs.roboflow.com/reference/authentication/authentication/find-your-roboflow-api-key)

~~~powershell
# Enter the key privately when PowerShell prompts you.
$bookDefectKey = Read-Host 'Roboflow private workspace key' -AsSecureString
$env:ROBOFLOW_API_KEY = [System.Net.NetworkCredential]::new('', $bookDefectKey).Password

# Download the generated YOLOv8 export into datasets/raw.
.\.venv\Scripts\python.exe -m src.dataset_utils download --workspace team-workspace --project book-defect-fork --version 1

# Clear the key from this terminal after the download.
Remove-Item Env:ROBOFLOW_API_KEY
~~~

For Roboflow’s own Python SDK or command-line tool, use its separate environment.

~~~powershell
# Create a separate environment for the Roboflow SDK.
py -3.12 -m venv .venv-roboflow

# Install and check the SDK packages in that environment.
.\.venv-roboflow\Scripts\python.exe -m pip install -r requirements-roboflow.txt
.\.venv-roboflow\Scripts\python.exe -m pip check
~~~
