"""Score a trained book defect detector on a YOLO validation or test split."""

# Functions in this file
# - matchPredictions()
# - metrics()
# - evalData()
# - writeCsv()
# - reportPath()
# - evaluate()
# - main()

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

import cv2

from src.book_region import overlapArea
from src.dataset_format import Dataset, DatasetError, loadDataset, readYaml, sha256File, writeJson
from src.dataset_inspection import labelFor, parseBox, splitFiles
from src.dataset_utils import projectRoot
from src.train import pickDevice


metricNames = ("precision", "recall", "map50", "map50_95")
# Keep weak predictions so YOLO can build the full precision-recall curve.
defaultConfidence = 0.001
nmsIou = 0.7


# Match same-class boxes once, in confidence order, in original image coordinates.
def matchPredictions(predictions, truth):
    correct = set()
    remaining = set(range(len(truth)))
    for i, pred in enumerate(predictions):
        poly = pred["original"]
        area = cv2.contourArea(poly)
        best = None
        bestIou = 0.5
        for j in sorted(remaining):
            cid, target = truth[j]
            if cid != pred["class"]:
                continue
            common = overlapArea(poly, target)
            union = area + cv2.contourArea(target) - common
            iou = common / union if union > 0 else 0
            if iou >= bestIou:
                best, bestIou = j, iou
        if best is not None:
            correct.add(i)
            remaining.remove(best)
    return correct, remaining


# Turn matched-box counts into the rates at one fixed confidence threshold.
def metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


# Check the chosen split and count its labeled boxes before scoring.
def evalData(path: Path, split: str) -> tuple[Dataset, list[Path], Counter]:
    dataset = loadDataset(path)
    if readYaml(dataset.yamlPath).get("download"):
        raise DatasetError("Use a prepared local dataset for evaluation.")
    issues: list = []
    images, _ = splitFiles(dataset, split, dataset.splits[split], issues)
    if issues or not images:
        raise DatasetError(f"Define a usable {split} split in {dataset.yamlPath}.")
    evaluated = set(images)
    for otherSplit, sources in dataset.splits.items():
        if otherSplit == split:
            continue
        otherImages, _ = splitFiles(dataset, otherSplit, sources, [])
        if evaluated.intersection(otherImages):
            raise DatasetError(f"The {split} split shares image files with {otherSplit}.")

    targets = Counter()
    for image in images:
        label = labelFor(image, dataset.yamlPath.parent)
        if not image.is_file() or not label.is_file():
            raise DatasetError(f"Missing {split} image or label for {image}.")
        if not label.resolve().is_relative_to(dataset.yamlPath.parent):
            raise DatasetError(f"The {split} label goes outside the dataset: {label}")
        for line, row in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not row.strip():
                continue
            try:
                targets[parseBox(row, dataset.names).classId] += 1
            except ValueError as error:
                raise DatasetError(f"{label}:{line}: {error}") from None
    if not targets:
        raise DatasetError(f"The {split} split has no ground-truth boxes.")
    return dataset, images, targets


# Write the report rows to a CSV with column names.
def writeCsv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# Use a relative path in the report when the file is inside this project.
def reportPath(path: Path) -> str:
    return path.relative_to(projectRoot).as_posix() if path.is_relative_to(projectRoot) else str(path)


# Score a checkpoint and save the metrics, plots, and example predictions.
def evaluate(args: argparse.Namespace) -> tuple[Path, dict]:
    split = args.split
    dataset, images, targets = evalData(args.dataset.expanduser(), split)
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise DatasetError(f"Checkpoint not found at {weights}. Train the baseline or provide --weights.")
    device = pickDevice(args.device)
    output = args.outputDir.expanduser().resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(projectRoot / "models" / "baseline" / ".ultralytics"))

    from ultralytics import YOLO, __version__ as yoloVersion

    model = YOLO(str(weights))
    if model.task != "detect" or model.names != dataset.names:
        raise DatasetError("Use a detection checkpoint with the same class IDs and names as the evaluation dataset.")
    # Pass the split explicitly so test runs use the held-out images.
    metrics = model.val(
        data=str(dataset.yamlPath),
        split=split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0,
        conf=args.conf,
        iou=nmsIou,
        plots=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=False,
    )
    report = Path(metrics.save_dir)
    overall = dict(zip(metricNames, map(float, metrics.box.mean_results())))
    indices = {int(classId): index for index, classId in enumerate(metrics.box.ap_class_index)}
    confusion = metrics.confusion_matrix.matrix
    # Columns are true classes. The last column is unmatched predictions on background.
    if round(float(confusion.sum(0)[:-1].sum())) != sum(targets.values()):
        raise DatasetError(f"The evaluated ground-truth count differs from the {split} annotations.")

    rows = []
    for classId, name in dataset.names.items():
        index = indices.get(classId)
        values = metrics.box.class_result(index) if index is not None else [0.0] * len(metricNames)
        truePos = int(confusion[classId, classId])
        # Leave scores blank for classes that have no examples in this split.
        rows.append({
            "class_id": classId,
            "class_name": name,
            f"{split}_instances": targets[classId],
            **{metric: float(value) if targets[classId] else None for metric, value in zip(metricNames, values)},
            "confusion_true_positives": truePos,
            "confusion_false_positives": int(confusion[classId, :].sum()) - truePos,
            "confusion_missed_defects": int(confusion[:, classId].sum()) - truePos,
        })
    writeCsv(report / "per_class.csv", tuple(rows[0]), rows)
    perImage = getattr(metrics.box, "image_metrics", {})
    if perImage:
        imageRows = [{f"{split}_image": name, **values} for name, values in sorted(perImage.items())]
        writeCsv(report / "per_image_errors.csv", tuple(imageRows[0]), imageRows)

    summary = {
        "split": split,
        "images": len(images),
        "ground_truth_boxes": sum(targets.values()),
        "dataset": reportPath(dataset.yamlPath),
        "dataset_yaml_sha256": sha256File(dataset.yamlPath),
        "checkpoint": reportPath(weights),
        "checkpoint_sha256": sha256File(weights),
        "evaluation": {
            "image_size": args.imgsz,
            "batch_size": args.batch,
            "device": device,
            "confidence": args.conf,
            "nms_iou": nmsIou,
            "ultralytics_version": yoloVersion,
        },
        "overall": overall,
        "per_class": rows,
    }
    writeJson(report / "evaluation.json", summary)
    return report, summary


# Read the evaluation options and print the scores and report folder.
def main() -> int:
    config = readYaml(projectRoot / "config.yaml")
    defaults = config["baseline"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=projectRoot / defaults["dataset"])
    parser.add_argument(
        "--weights", type=Path,
        default=projectRoot / defaults["output_dir"] / "baseline" / "weights" / "best.pt",
    )
    parser.add_argument("--imgsz", type=int, default=defaults["image_size"])
    parser.add_argument("--batch", type=int, default=defaults["batch_size"])
    parser.add_argument("--device", default=str(defaults["device"]))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--conf", type=float, default=defaultConfidence, help="Minimum confidence from 0 to 1.")
    parser.add_argument("--output-dir", dest="outputDir", metavar="OUTPUT_DIR", type=Path)
    args = parser.parse_args()
    if args.outputDir is None:
        args.outputDir = projectRoot / config["dataset"]["reports_dir"] / f"baseline-{args.split}"
    if args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("Batch must be positive and image size must be a positive multiple of 32.")
    if not 0 <= args.conf <= 1:
        parser.error("Confidence must be between 0 and 1.")
    try:
        output, summary = evaluate(args)
    except (DatasetError, OSError, UnicodeError, RuntimeError, ModuleNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for name, value in summary["overall"].items():
        print(f"{name}: {value:.4f}")
    splitName = "Held-out test" if args.split == "test" else "Validation"
    print(f"{splitName} reports: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
