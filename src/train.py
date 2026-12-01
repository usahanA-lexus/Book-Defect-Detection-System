"""Train the YOLOv8n book defect baseline or run a one-epoch smoke test."""

# Functions in this file
# - trainingData()
# - smokeData()
# - pickDevice()
# - trainModel()
# - trainModel.reference()
# - main()

import argparse
from contextlib import nullcontext
from pathlib import Path
import os
import random
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from src.dataset_format import Dataset, DatasetError, loadDataset, readYaml, sha256File, writeJson
from src.dataset_inspection import labelFor, parseBox, splitFiles
from src.dataset_utils import projectRoot
from src.preprocess import writeDataYaml


smokeSizes = {"train": 24, "val": 12}


# Check the training and validation files and look for overlap between splits.
def trainingData(path: Path) -> tuple[Dataset, dict[str, list[Path]]]:
    if not path.exists():
        raise DatasetError(f"Processed dataset not found at {path}. Run python -m src.preprocess first.")
    dataset = loadDataset(path)
    if readYaml(dataset.yamlPath).get("download"):
        raise DatasetError("Prepare a local dataset before training.")
    splits = {}
    used = set()
    for split, sources in dataset.splits.items():
        if split == "test" and not sources:
            continue
        issues: list = []
        images, _ = splitFiles(dataset, split, sources, issues)
        if issues or not images:
            raise DatasetError(f"Training requires a usable {split} split in {dataset.yamlPath}.")
        if used.intersection(images):
            raise DatasetError("Dataset splits reference the same image files.")
        used.update(images)
        # Test images only take part in the overlap check here.
        if split == "test":
            continue

        boxes = 0
        for image in images:
            label = labelFor(image, dataset.yamlPath.parent)
            if not image.is_file() or not label.is_file():
                raise DatasetError(f"Missing image or label for {image}.")
            for line, row in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not row.strip():
                    continue
                try:
                    parseBox(row, dataset.names)
                except ValueError as error:
                    raise DatasetError(f"{label}:{line}: {error}. Run preprocessing before training.") from None
                boxes += 1
        if not boxes:
            raise DatasetError(f"The {split} split needs at least one annotated image.")
        splits[split] = images
    return dataset, splits


# Copy a small train and validation sample for a quick practice run.
def smokeData(dataset: Dataset, splits: dict[str, list[Path]], root: Path, seed: int) -> tuple[Path, dict]:
    rng = random.Random(seed)
    selections = {}
    base = dataset.yamlPath.parent
    for split, size in smokeSizes.items():
        images = splits[split]
        chosen = rng.sample(images, min(size, len(images)))
        # A tiny random sample can miss every image that has a box.
        firstLabeled = next(
            image for image in images
            if labelFor(image, base).read_text(encoding="utf-8-sig").strip()
        )
        if firstLabeled not in chosen:
            chosen[-1] = firstLabeled
        imgDir = root / "images" / split
        labelDir = root / "labels" / split
        imgDir.mkdir(parents=True)
        labelDir.mkdir(parents=True)
        for image in chosen:
            label = labelFor(image, base)
            shutil.copyfile(image, imgDir / image.name)
            shutil.copyfile(label, labelDir / label.name)
        selections[split] = [image.relative_to(base).as_posix() for image in chosen]
    yamlPath = root / "data.yaml"
    writeDataYaml(yamlPath, list(dataset.names.values()), tuple(smokeSizes))
    return yamlPath, selections


# Turn the device option into a CPU or GPU that PyTorch can use.
def pickDevice(requested: str) -> str | int:
    import torch

    requested = requested.casefold()
    if requested == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    requested = requested.removeprefix("cuda:") if requested != "cuda" else "0"
    if requested.isdecimal() and int(requested) < torch.cuda.device_count():
        return int(requested)
    raise DatasetError("Choose auto, cpu, or the index of an available CUDA GPU.")


# Run YOLO training and save the checkpoint and run details.
def trainModel(args: argparse.Namespace) -> Path:
    dataset, splits = trainingData(args.dataset.expanduser())
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise DatasetError(f"Weights not found at {weights}. Download the YOLOv8n checkpoint as shown in the README.")
    device = pickDevice(args.device)
    output = args.outputDir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / ".ultralytics"))

    from ultralytics import YOLO
    import torch

    epochs = 1 if args.smoke else args.epochs
    batch = min(args.batch, 4) if args.smoke else args.batch
    # Use small rotations and color changes to keep tiny defects visible.
    params = {
        "epochs": epochs,
        "imgsz": args.imgsz,
        "batch": batch,
        "device": device,
        "seed": args.seed,
        # Loading images in this process keeps the Windows setup simple.
        "workers": 0,
        "amp": False,
        "degrees": 3.0,
        "translate": 0.03,
        "scale": 0.10,
        "hsv_h": 0.005,
        "hsv_s": 0.15,
        "hsv_v": 0.15,
        "fliplr": 0.0,
        "flipud": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
    }
    selections = {}
    model = YOLO(str(weights))
    isCuda = isinstance(device, int)
    if isCuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    # Put smoke-test labels and caches in a temporary folder.
    scratch = TemporaryDirectory(prefix=".smoke-input-", dir=output) if args.smoke else nullcontext()
    with scratch as tempDir:
        trainYaml = dataset.yamlPath
        if tempDir:
            trainYaml, selections = smokeData(dataset, splits, Path(tempDir), args.seed)
        model.train(
            data=str(trainYaml),
            project=str(output),
            name="smoke" if args.smoke else "baseline",
            exist_ok=False,
            plots=True,
            **params,
        )
    elapsed = perf_counter() - started
    memory = {
        "device": torch.cuda.get_device_name(device) if isCuda else "CPU",
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if isCuda else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if isCuda else None,
    }
    trainer = model.trainer
    if trainer is None or trainer.save_dir is None:
        raise DatasetError("Training did not report an output directory.")
    run = Path(trainer.save_dir)
    if not (run / "weights" / "best.pt").is_file() or not (run / "results.csv").is_file():
        raise DatasetError(f"Training did not save the expected checkpoint and results in {run}.")

    # Keep checkpoint and dataset paths relative when they belong to this project.
    def reference(path: Path, base: Path) -> str:
        return path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)

    writeJson(run / "run.json", {
        "mode": "smoke" if args.smoke else "baseline",
        "dataset": reference(dataset.yamlPath, projectRoot),
        "dataset_yaml_sha256": sha256File(dataset.yamlPath),
        "weights": reference(weights, projectRoot),
        "weights_sha256": sha256File(weights),
        "training": params,
        "resources": memory,
        "images_per_split": {split: len(selections.get(split, images)) for split, images in splits.items()},
        "sample_paths": selections,
    })
    return run


# Read the training options and start the requested run.
def main() -> int:
    settings = readYaml(projectRoot / "config.yaml")["baseline"]
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Train for one epoch using a small train and validation subset.")
    mode.add_argument("--epochs", type=int, help="Run baseline training for the specified number of epochs.")
    parser.add_argument("--dataset", type=Path, default=projectRoot / settings["dataset"])
    parser.add_argument("--weights", type=Path, default=projectRoot / settings["weights"])
    parser.add_argument("--imgsz", type=int, default=settings["image_size"])
    parser.add_argument("--batch", type=int, default=settings["batch_size"])
    parser.add_argument("--device", default=str(settings["device"]))
    parser.add_argument(
        "--output-dir",
        dest="outputDir",
        metavar="OUTPUT_DIR",
        type=Path,
        default=projectRoot / settings["output_dir"],
    )
    parser.add_argument("--seed", type=int, default=settings["seed"])
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs < 1) or args.batch < 1 or args.seed < 0:
        parser.error("Epochs and batch size must be positive, and the seed must be nonnegative.")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("Image size must be a positive multiple of 32.")
    try:
        run = trainModel(args)
    except (DatasetError, OSError, UnicodeError, RuntimeError, ModuleNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Training artifacts: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
