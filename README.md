# Book Defect Detection System

CS 559 at San Diego State University · Team Error 404 · Alexus Aguirre Arias and Itali Pizarro Valentin

This project trains YOLOv8n to draw boxes around visible damage in photos of books and comics. Each box has a label, such as `crease` or `tear`.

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
- `per_image_errors.csv` gives examples to look up by filename. Its counts use a low confidence cutoff so the evaluation can include weak detections.

**Precision** tells you how often the model’s detections are correct. **Recall** tells you how much of the labeled damage it finds. **mAP** summarizes how well it detects and locates damage across confidence levels.

For another run, use `--weights` to point to that run’s `best.pt`. To score validation images, pass `--split val`. For a fair comparison, use the same dataset, split, and image size for both checkpoints and give each one its own `--output-dir`.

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
