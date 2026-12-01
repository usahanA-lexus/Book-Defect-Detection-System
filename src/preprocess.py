"""Prepare a Roboflow detection export for baseline training."""

# Functions in this file
# - toBox()
# - readBoxes()
# - yoloRow()
# - writeDataYaml()
# - prepare()
# - main()

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

from src.dataset_format import DatasetError, loadDataset, readYaml, sha256File, writeJson
from src.dataset_inspection import Box, labelFor, parseBox, drawSamples, splitFiles
from src.dataset_utils import projectRoot


edgeTolerance = 1e-5
roboflowSuffix = re.compile(r"\.rf\.[a-f0-9]+$", re.IGNORECASE)


# Turn an export row into a valid box and note any repair.
def toBox(row: str, names: dict[int, str]) -> tuple[Box, str | None]:
    fields = row.split()
    if len(fields) == 5:
        # Some coordinates round slightly outside the image. Clip those tiny overflows.
        box = parseBox(row, names, edgeSlack=edgeTolerance)
        left, top, right, bottom = (
            max(0.0, min(1.0, coordinate)) for coordinate in box.xyxy
        )
        bounds = (left, top, right, bottom)
        return Box(box.classId, bounds), "edge_boxes_clipped" if bounds != box.xyxy else None
    if len(fields) < 7 or len(fields) % 2 != 1:
        raise ValueError("Expected a detection box or a polygon with at least three vertices.")
    classId = int(fields[0])
    if classId not in names:
        raise ValueError(f"Class ID {classId} is absent from data.yaml.")
    coordinates = list(map(float, fields[1:]))
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in coordinates):
        raise ValueError("Polygon coordinates must be finite values in [0, 1].")
    xs, ys = coordinates[::2], coordinates[1::2]
    points = list(zip(xs, ys))
    area = math.fsum(x1 * y2 - y1 * x2 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))
    if abs(area) <= 1e-12:
        raise ValueError("Polygon must enclose a nonzero area.")
    # Training needs a rectangle around the whole polygon.
    return Box(classId, (min(xs), min(ys), max(xs), max(ys))), "polygons_converted"


# Read an image's labels and keep the boxes for the classes we train on.
def readBoxes(path: Path, names: dict[int, str], remap: dict[int, int], counts: Counter) -> list[Box]:
    boxes = []
    for line, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not row.strip():
            continue
        try:
            box, repair = toBox(row, names)
        except ValueError as error:
            raise DatasetError(f"{path}:{line}: {error}") from None
        if box.classId not in remap:
            counts["excluded_annotations"] += 1
            continue
        if repair:
            counts[repair] += 1
        boxes.append(Box(remap[box.classId], box.xyxy))
    return boxes


# Write a box using YOLO's center, width, and height format.
def yoloRow(box: Box) -> str:
    left, top, right, bottom = box.xyxy
    values = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
    return f"{box.classId} " + " ".join(f"{value:.12g}" for value in values)


# Save the split paths and class names for YOLO.
def writeDataYaml(path: Path, names: list[str], splits: tuple[str, ...]) -> None:
    config: dict[str, str | list[str]] = {split: f"images/{split}" for split in splits}
    config["names"] = names
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


# Build a training copy of the dataset and save its class mapping and previews.
def prepare(source: Path, output: Path, excluded: list[str]) -> dict:
    source = source.expanduser().resolve()
    dataset = loadDataset(source)
    sourceBase = dataset.yamlPath.parent
    sourceDir = source if source.is_dir() else sourceBase
    output = output.expanduser().resolve()
    if output.is_relative_to(sourceDir) or sourceDir.is_relative_to(output):
        raise DatasetError("Choose a separate processed dataset directory.")
    if output.exists():
        raise DatasetError(f"Processed dataset already exists at {output}. Choose a new output directory.")
    exclude = {name.casefold() for name in excluded}
    kept = {oldId: name for oldId, name in dataset.names.items() if name.casefold() not in exclude}
    # Removing barcode and label leaves gaps. Give the remaining classes consecutive IDs.
    remap = {oldId: newId for newId, oldId in enumerate(kept)}
    if not remap:
        raise DatasetError("At least one class must remain after filtering.")

    stats = {}
    fileSplits: dict[str, str] = {}
    photoSplits: dict[str, str] = {}
    samples = defaultdict(list)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as tempDir:
        stage = Path(tempDir) / "dataset"
        for split, sources in dataset.splits.items():
            issues: list = []
            images, foundLabels = splitFiles(dataset, split, sources, issues)
            if issues or not images:
                detail = f" {issues[0]['detail']}" if issues else ""
                raise DatasetError(f"The source needs a usable {split} split.{detail}")
            counts = Counter(dict.fromkeys((
                "images", "boxes", "background_images", "excluded_annotations", "edge_boxes_clipped", "polygons_converted",
            ), 0))
            classCounts = Counter()
            paths = set()
            paired = set()
            imgDir = stage / "images" / split
            labelDir = stage / "labels" / split
            imgDir.mkdir(parents=True)
            labelDir.mkdir(parents=True)
            for imgPath in images:
                labelPath = labelFor(imgPath, sourceBase)
                stem = imgPath.stem.casefold()
                if stem in paths:
                    raise DatasetError(f"Images in {split} would share a label filename: {imgPath.name}")
                paths.add(stem)
                paired.add(labelPath)
                if not imgPath.is_file() or not labelPath.is_file():
                    raise DatasetError(f"Missing image or label for {imgPath}.")
                if not labelPath.resolve().is_relative_to(sourceBase):
                    raise DatasetError(f"Label goes outside the source dataset: {labelPath}")
                try:
                    with Image.open(imgPath) as image:
                        image.load()
                except (OSError, ValueError, Image.DecompressionBombError):
                    raise DatasetError(f"Unreadable image: {imgPath}") from None
                # Roboflow copies can have different hashes and still come from the same photo.
                photoKey = roboflowSuffix.sub("", stem)
                fileSplit = fileSplits.setdefault(sha256File(imgPath), split)
                photoSplit = photoSplits.setdefault(photoKey, split) if photoKey != stem else split
                if fileSplit != split or photoSplit != split:
                    raise DatasetError(f"A photo is present in multiple splits: {imgPath.name}")
                boxes = readBoxes(labelPath, dataset.names, remap, counts)
                copied = imgDir / imgPath.name
                shutil.copyfile(imgPath, copied)
                # Keep an empty label when filtering removes every box from an image.
                labelDir.joinpath(labelPath.name).write_text(
                    "".join(f"{yoloRow(box)}\n" for box in boxes), encoding="ascii",
                )
                counts["images"] += 1
                counts["boxes"] += len(boxes)
                counts["background_images"] += int(not boxes)
                classCounts.update(box.classId for box in boxes)
                for classId in set(box.classId for box in boxes):
                    if not samples[classId]:
                        samples[classId].append((copied, boxes))
            if foundLabels - paired:
                raise DatasetError(f"The {split} split contains orphan labels.")
            stats[split] = {
                **counts,
                "class_boxes": {name: classCounts[remap[oldId]] for oldId, name in kept.items()},
            }

        names = list(kept.values())
        writeDataYaml(stage / "data.yaml", names, tuple(dataset.splits))
        drawSamples(stage / "previews", loadDataset(stage / "data.yaml"), samples)
        sourceManifest = sourceDir / "source.json"
        zipHash = None
        if sourceManifest.is_file():
            zipHash = json.loads(sourceManifest.read_text(encoding="utf-8")).get("archive_sha256")
        summary = {
            "source_export": dataset.roboflow,
            "source_archive_sha256": zipHash,
            "class_mapping": [
                {"name": name, "source_id": classId, "mapped_id": remap.get(classId)}
                for classId, name in dataset.names.items()
            ],
            "splits": stats,
        }
        writeJson(stage / "preparation.json", summary)
        if output.exists():
            raise DatasetError(f"Processed dataset already exists at {output}.")
        stage.rename(output)
    return summary


# Read the preprocessing options and print the new split counts.
def main() -> int:
    settings = readYaml(projectRoot / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=projectRoot / settings["dataset"]["baseline_source"])
    parser.add_argument(
        "--output-dir",
        dest="outputDir",
        metavar="OUTPUT_DIR",
        type=Path,
        default=projectRoot / Path(settings["baseline"]["dataset"]).parent,
    )
    args = parser.parse_args()
    try:
        summary = prepare(args.source, args.outputDir, settings["baseline"]["excluded_classes"])
    except (DatasetError, OSError, UnicodeError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for split, counts in summary["splits"].items():
        print(f"{split}: {counts['images']} images, {counts['boxes']} retained boxes")
    print(f"Processed dataset: {args.outputDir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
