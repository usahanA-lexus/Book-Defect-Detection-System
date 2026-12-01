"""Report dataset quality and render examples from the source annotations."""

# Functions in this file
# - relativePath()
# - addIssue()
# - labelFor()
# - splitFiles()
# - parseBox()
# - inspectLabel()
# - drawChart()
# - drawSamples()
# - tableCell()
# - writeReport()
# - inspectDataset()

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from src.dataset_format import Dataset, DatasetError, imageSuffixes, resolveInside, sha256File, writeJson


@dataclass(frozen=True)
class Box:
    classId: int
    # Left, top, right, bottom. Each value is relative to the image size.
    xyxy: tuple[float, float, float, float]


# Show a file path relative to the dataset folder.
def relativePath(dataset: Dataset, path: Path) -> str:
    return path.relative_to(dataset.yamlPath.parent).as_posix()


# Record a problem with its file path and a line number when available.
def addIssue(issues: list, kind: str, split: str, path: str, detail: str, line: int | None = None) -> None:
    issue: dict[str, str | int] = {"kind": kind, "split": split, "path": path, "detail": detail}
    if line is not None:
        issue["line"] = line
    issues.append(issue)


# Find the label file path that belongs to an image.
def labelFor(image: Path, base: Path) -> Path:
    parts = list(image.relative_to(base).parts)
    # YOLO keeps a .txt label under labels/ with the same name as the image.
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            break
    return base.joinpath(*parts).with_suffix(".txt")


# Find the images and label files for one dataset split.
def splitFiles(dataset: Dataset, split: str, sources: tuple[Path, ...], issues: list) -> tuple[list[Path], set[Path]]:
    images = set()
    labels = set()
    base = dataset.yamlPath.parent
    for source in sources:
        if source.is_dir() or (not source.exists() and not source.suffix):
            images.update(
                path for path in source.rglob("*")
                if path.suffix.lower() in imageSuffixes and path.is_file() and path.resolve().is_relative_to(base)
            )
            labelDir = labelFor(source / "image.jpg", base).parent
            if labelDir != source:
                labels.update(
                    path for path in labelDir.rglob("*.txt")
                    if path.is_file() and path.resolve().is_relative_to(base)
                )
            if not source.is_dir():
                addIssue(issues, "missing_split_source", split, relativePath(dataset, source), "Image directory is missing.")
        elif source.suffix.lower() in imageSuffixes:
            images.add(source)
        elif source.is_file() and source.suffix.lower() == ".txt":
            try:
                entries = source.read_text(encoding="utf-8-sig").splitlines()
            except (OSError, UnicodeError):
                addIssue(issues, "unreadable_manifest", split, relativePath(dataset, source), "Could not read image list.")
                continue
            for line, entry in enumerate(entries, start=1):
                entry = entry.strip()
                if not entry:
                    continue
                entry = entry.replace("\\", "/")
                try:
                    directory = source.parent if entry.startswith(("./", "../")) else dataset.root
                    image = resolveInside(base, directory, entry)
                    if image.suffix.lower() not in imageSuffixes:
                        raise DatasetError("Expected a supported image filename.")
                    images.add(image)
                except DatasetError as error:
                    addIssue(issues, "invalid_manifest_entry", split, relativePath(dataset, source), str(error), line)
        else:
            addIssue(
                issues, "missing_split_source", split, relativePath(dataset, source),
                "Expected an image directory, an image file, or a readable TXT image list.",
            )
    return sorted(images), labels


# Read a YOLO label line and check that its box fits the image.
def parseBox(row: str, names: dict[int, str], edgeSlack: float = 1e-6) -> Box:
    fields = row.split()
    if len(fields) != 5:
        raise ValueError("Expected class ID and four normalized detection coordinates.")
    try:
        classId = int(fields[0])
        x, y, width, height = map(float, fields[1:])
    except ValueError:
        raise ValueError("Class ID or coordinates are not numeric in the expected format.") from None
    if classId not in names:
        raise ValueError(f"Class ID {classId} is absent from data.yaml.")
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y, width, height)):
        raise ValueError("Coordinates must be finite values in [0, 1].")
    if width <= 0 or height <= 0:
        raise ValueError("Box width and height must be positive.")
    left, top, right, bottom = x - width / 2, y - height / 2, x + width / 2, y + height / 2
    if min(left, top) < -edgeSlack or max(right, bottom) > 1 + edgeSlack:
        raise ValueError("Box extends outside the image.")
    return Box(classId, (left, top, right, bottom))


# Read one label file and record its boxes and any problems.
def inspectLabel(dataset: Dataset, split: str, path: Path, issues: list, counts: Counter) -> list[Box]:
    relative = relativePath(dataset, path)
    if not path.resolve().is_relative_to(dataset.yamlPath.parent):
        addIssue(issues, "invalid_label_path", split, relative, "Label resolves outside the dataset.")
        return []
    # An empty label can be intentional. A missing file needs its own warning.
    if not path.is_file():
        counts["missing_label_files"] += 1
        addIssue(issues, "missing_label", split, relative, "No label file. Verify whether this image is background.")
        return []
    counts["label_files"] += 1
    try:
        rows = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        addIssue(issues, "unreadable_label", split, relative, "Could not read annotations as UTF-8 text.")
        return []

    boxes = []
    for line, row in enumerate(rows, start=1):
        if not row.strip():
            continue
        counts["annotation_rows"] += 1
        try:
            boxes.append(parseBox(row, dataset.names))
        except ValueError as error:
            counts["invalid_boxes"] += 1
            addIssue(issues, "invalid_box", split, relative, str(error), line)
    if not any(row.strip() for row in rows):
        counts["empty_label_files"] += 1
    counts["valid_boxes"] += len(boxes)
    return boxes


# Make a chart of how many valid boxes each class has.
def drawChart(path: Path, summary: dict) -> None:
    classes = summary["classes"]
    # Save the chart from the command line without opening a plot window.
    figure = Figure(figsize=(8, max(3, len(classes) * 0.38 + 1.5)), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    positions = range(len(classes))
    totals = [entry["valid_boxes"] for entry in classes]
    bars = axis.barh(positions, totals, color="#286d76")
    axis.set_yticks(list(positions), [entry["name"] for entry in classes])
    axis.bar_label(bars, padding=4)
    axis.set_xlim(0, max(1, max(totals)) * 1.15)
    axis.invert_yaxis()
    axis.set_xlabel("Valid annotated boxes")
    axis.set_title("Book defect dataset · class distribution")
    figure.savefig(path, dpi=150)


# Save example photos with their labeled boxes drawn on top.
def drawSamples(directory: Path, dataset: Dataset, samples: dict) -> dict[int, list[str]]:
    directory.mkdir()
    paths = {}
    for classId, examples in sorted(samples.items()):
        paths[classId] = []
        for number, (imgPath, boxes) in enumerate(examples, start=1):
            with Image.open(imgPath) as source:
                image = source.convert("RGB")
            image.thumbnail((1200, 1200))
            width, height = image.size
            drawing = ImageDraw.Draw(image)
            # Draw the selected class last so its yellow boxes stay visible.
            for box in sorted(boxes, key=lambda box: box.classId == classId):
                left, top, right, bottom = (
                    min(max(round(value * size), 0), size - 1)
                    for value, size in zip(box.xyxy, (width, height, width, height))
                )
                color = "#ffda54" if box.classId == classId else "#67e4f3"
                drawing.rectangle((left, top, right, bottom), outline=color, width=2)
                drawing.text(
                    (left, max(1, top - 13)), dataset.names[box.classId],
                    fill=color, stroke_width=2, stroke_fill="#222222",
                )
            name = f"class-{classId:02d}-{number:02d}.png"
            image.save(directory / name)
            paths[classId].append(f"samples/{name}")
    return paths


# Escape characters that would break a Markdown table.
def tableCell(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", " ").replace("\r", " ")


# Turn the inspection summary into a Markdown report.
def writeReport(path: Path, summary: dict) -> None:
    lines = [
        "# Dataset inspection", "",
        "Counts describe files in the inspected export. Annotation rows are from labels paired with image files.",
        "Missing labels need review and may be intentional background images. Empty files contain zero boxes.", "",
        "## Splits", "",
        "| Split | Configured | Image files | Readable | Missing images | Label files | Empty labels | Missing labels | Rows | Valid boxes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, stats in summary["splits"].items():
        lines.append(
            f"| {split} | {'Yes' if stats['configured'] else 'No'} | {stats['images_found']} | "
            f"{stats['readable_images']} | {stats['missing_images']} | {stats['label_files']} | "
            f"{stats['empty_label_files']} | {stats['missing_label_files']} | {stats['annotation_rows']} | "
            f"{stats['valid_boxes']} |"
        )
    lines.extend([
        "", "## Class distribution", "",
        "[Open the class distribution chart](class_distribution.png). Yellow boxes highlight the class shown in each sample.", "",
        "| Class ID | Class | Train | Validation | Test | Total | Samples |",
        "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for entry in summary["classes"]:
        samples = " · ".join(f"[{index}]({sample})" for index, sample in enumerate(entry["samples"], 1)) or "—"
        counts = entry["by_split"]
        lines.append(
            f"| {entry['id']} | {tableCell(entry['name'])} | {counts['train']} | {counts['val']} | "
            f"{counts['test']} | {entry['valid_boxes']} | {samples} |"
        )
    lines.extend(["", "## Resolutions", "", "| Pixels | Images |", "| --- | ---: |"])
    lines.extend(f"| {size} | {count} |" for size, count in summary["resolutions"].items())
    if not summary["resolutions"]:
        lines.append("| — | 0 |")

    lines.extend(["", "## Annotation and file checks", ""])
    lines.extend(f"- {kind.replace('_', ' ').capitalize()} — {count}" for kind, count in summary["issue_counts"].items())
    lines.append(f"- Exact duplicate groups spanning splits — {len(summary['cross_split_duplicates'])}")
    lines.append(f"- Valid boxes with unreadable images — {summary['totals']['boxes_on_unreadable_images']}")
    lines.extend(["", "See [inspection.json](inspection.json) for affected paths, line numbers, and duplicate groups.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


# Check all splits and save the summary, chart, and example photos.
def inspectDataset(dataset: Dataset, output: Path, samplesPerClass: int) -> dict:
    if output.exists():
        raise DatasetError(f"Report directory already exists at {output}. Choose a new path.")
    issues = []
    samples = defaultdict(list)
    hashes = defaultdict(list)
    classCounts = {}
    stats = {}
    resolutions = Counter()
    totals = Counter()
    base = dataset.yamlPath.parent
    for split, sources in dataset.splits.items():
        counts = Counter(dict.fromkeys((
            "images_found", "readable_images", "missing_images", "label_files", "missing_label_files",
            "empty_label_files", "annotation_rows", "valid_boxes", "invalid_boxes", "boxes_on_unreadable_images",
        ), 0))
        splitResolutions = Counter()
        classCounts[split] = Counter()
        images, labelFiles = splitFiles(dataset, split, sources, issues)
        pairedLabels = set()
        for imgPath in images:
            relative = relativePath(dataset, imgPath)
            if not imgPath.is_file():
                counts["missing_images"] += 1
                addIssue(issues, "missing_image", split, relative, "Referenced image file is missing.")
                continue
            counts["images_found"] += 1
            label = labelFor(imgPath, base)
            pairedLabels.add(label)
            boxes = inspectLabel(dataset, split, label, issues, counts)
            classCounts[split].update(box.classId for box in boxes)
            try:
                with Image.open(imgPath) as image:
                    image.load()
                    width, height = image.size
                digest = sha256File(imgPath)
            except (OSError, ValueError, Image.DecompressionBombError):
                counts["boxes_on_unreadable_images"] += len(boxes)
                addIssue(issues, "corrupt_image", split, relative, "Could not decode or read the image.")
                continue
            counts["readable_images"] += 1
            splitResolutions[f"{width}×{height}"] += 1
            # Compare file contents so renamed copies still show up as duplicates.
            hashes[digest].append({"split": split, "path": relative})
            for classId in sorted({box.classId for box in boxes}):
                if len(samples[classId]) < samplesPerClass:
                    samples[classId].append((imgPath, boxes))
        for orphan in sorted(labelFiles - pairedLabels):
            addIssue(
                issues, "orphan_label", split, relativePath(dataset, orphan),
                "No matching image file in this split's image directory.",
            )
        if sources and not images:
            addIssue(issues, "empty_split", split, "", "The configured split contains no supported images.")
        stats[split] = {
            "configured": bool(sources),
            "sources": [relativePath(dataset, source) for source in sources],
            **counts,
            "resolutions": dict(sorted(splitResolutions.items())),
        }
        resolutions.update(splitResolutions)
        totals.update(counts)

    summary = {
        "data_yaml": dataset.yamlPath.name,
        "export_metadata": dataset.roboflow,
        "totals": dict(totals),
        "splits": stats,
        "resolutions": dict(sorted(resolutions.items())),
        "classes": [],
        "issue_counts": dict(sorted(Counter(issue["kind"] for issue in issues).items())),
        "issues": issues,
        "cross_split_duplicates": [
            {"sha256": digest, "images": matches}
            for digest, matches in sorted(hashes.items())
            if len({match["split"] for match in matches}) > 1
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".inspect-", dir=output.parent) as tempDir:
        stage = Path(tempDir) / "report"
        stage.mkdir()
        samplePaths = drawSamples(stage / "samples", dataset, samples)
        for classId, name in dataset.names.items():
            bySplit = {split: counts[classId] for split, counts in classCounts.items()}
            summary["classes"].append({
                "id": classId, "name": name, "valid_boxes": sum(bySplit.values()),
                "by_split": bySplit, "samples": samplePaths.get(classId, []),
            })
        writeJson(stage / "inspection.json", summary)
        writeReport(stage / "inspection.md", summary)
        drawChart(stage / "class_distribution.png", summary)
        if output.exists():
            raise DatasetError(f"Report directory already exists at {output}. Choose a new path.")
        stage.rename(output)
    return summary
