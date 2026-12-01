
"""Prepare a conservative external-data expansion and compare it with A1 on validation."""

# Functions in this file
# - readDamage(), mapDamage(), imageRows(), findGroups(), prepare(), fixedClassRows()
# - runExperiment(), prepareFiveClass(), trainFiveClass(), compareFiveClass(), writeFiveClassReport(), main()

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from itertools import combinations
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.annotation_review import classes, loadJson, saveJson, verifyFrozen
from src.book_region import acceptsPrediction, boxPolygon, findBook, fullFrameBoundary
from src.compare_curated import drawTaxonomyExamples, percent, score, scoreTaxonomy, thresholds
from src.curate_dataset import fingerprint
from src.dataset_format import DatasetError, loadDataset, sha256File
from src.dataset_inspection import Box, labelFor, parseBox, splitFiles
from src.dataset_utils import projectRoot
from src.evaluate import matchPredictions, metrics, writeCsv
from src.preprocess import roboflowSuffix, toBox, writeDataYaml, yoloRow
from src.review_geometry import boxOverlap
from src.train import trainModel, trainingData


primaryMap = {"Ripped": "tear", "Spot": "spot"}
referenceMap = {"ripped": "tear", "stain": "stain"}
datasetRoot = projectRoot / "datasets"
base = datasetRoot / "processed/baseline_curated_v1"
expanded = datasetRoot / "processed/baseline_expanded_v1"
sources = datasetRoot / "raw/roboflow-external-audit"
reports = projectRoot / "outputs/reports"
report = reports / "expanded-v1"
modelRoot = projectRoot / "models/baseline"
baseRun = modelRoot / "curated-a1-640/baseline"
incRun = modelRoot / "expanded-v1-640"
fiveClassDataset = datasetRoot / "processed/baseline_expanded_five_v1"
fiveClassRun = modelRoot / "expanded-five-v1-640"
fiveNames = ("annotations", "material_damage", "crease", "mark", "discoloration")
fiveMapping = (0, 1, 2, 3, 1, 4, 4, 1)


# Photo and physical-book groups already documented in the WXQ v3 source audit.
wxqKnownGroups = (('IMG_1144_jpg', 'IMG_1642_jpg', 'IMG_1024_jpg'),
 ('IMG_1159_jpg', 'IMG_1677_jpg'),
 ('IMG_1225_jpg', 'IMG_1074_jpg'),
 ('IMG_1288_jpg', 'IMG_1423_jpg'),
 ('IMG_1292_jpg', 'IMG_1498_jpg'),
 ('IMG_1316_jpg', 'IMG_351_jpg', 'IMG_7_jpg'),
 ('IMG_1437_jpg', 'IMG_1116_jpg'),
 ('IMG_1442_jpg', 'IMG_1686_jpg'),
 ('IMG_1483_jpg', 'IMG_1596_jpg'),
 ('IMG_1652_jpg', 'IMG_170_jpg'),
 ('IMG_1660_jpg', 'IMG_111_jpg'),
 ('IMG_1068_jpg', 'IMG_1108_jpg'),
 ('IMG_1098_jpg', 'IMG_1118_jpg'),
 ('IMG_1120_jpg', 'IMG_1143_jpg'),
 ('IMG_1781_jpg', 'IMG_251_jpg', 'IMG_1516_jpg'),
 ('IMG_1208_jpg', 'IMG_1223_jpg'),
 ('IMG_1542_jpg', 'IMG_1015_jpg'),
 ('IMG_1592_jpg', 'IMG_1039_jpg'),
 ('IMG_487_jpg', 'IMG_1067_jpg'))


# Read format-valid regions, skipping irrelevant metadata and rejecting conflicting geometry.
def readDamage(dataset, path, polygons=False):
    regions = []
    ignored = 0
    seen = set()
    label = labelFor(path, dataset.yamlPath.parent)
    if not label.is_file():
        raise ValueError("missing label file")
    for row in label.read_text(encoding="utf-8-sig").splitlines():
        if not row.strip():
            continue
        try:
            box = toBox(row, dataset.names)[0] if polygons else parseBox(row, dataset.names)
        except ValueError as error:
            raise ValueError("invalid annotation format or coordinates") from error
        name = dataset.names[box.classId]
        if name in ("Barcode", "Tag"):
            ignored += 1
            continue
        key = (box.classId, box.xyxy)
        if key in seen:
            continue
        seen.add(key)
        a, b, c, d = box.xyxy
        if min(c - a, d - b) * 640 < 4 or (c - a) * (d - b) > 0.55:
            raise ValueError("suspicious tiny or oversized damage box")
        if any(boxOverlap(box.xyxy, old.xyxy) >= 0.90 for _, old in regions):
            raise ValueError("near-duplicate or conflicting damage boxes")
        regions.append((name, box))
    return regions, ignored


# Require a compatible primary label and, if present, a complete compatible alternate.
def mapDamage(regions, reference):
    if not regions:
        raise ValueError("no confirmed damage annotation")
    if any(name not in primaryMap for name, _ in regions):
        raise ValueError("ambiguous WXQ damage class")
    mapped = [primaryMap[name] for name, _ in regions]
    if reference is not None:
        if not reference or any(name not in referenceMap for name, _ in reference):
            raise ValueError("empty or ambiguous UsedBook annotations")
        chosen = set()
        for i, (name, box) in enumerate(regions):
            matches = [
                (boxOverlap(box.xyxy, other.xyxy), j, referenceMap[otherName])
                for j, (otherName, other) in enumerate(reference)
                if j not in chosen and ((name == "Ripped" and otherName == "ripped")
                                        or (name == "Spot" and otherName == "stain"))
            ]
            overlap, index, target = max(matches, default=(0.0, -1, ""))
            if overlap < 0.50:
                raise ValueError("unmatched or conflicting UsedBook damage")
            chosen.add(index)
            mapped[i] = target
        if len(chosen) != len(reference):
            raise ValueError("unmatched or conflicting UsedBook damage")
    return [Box(classes.index(name), box.xyxy) for name, (_, box) in zip(mapped, regions)]


# Index image splits, source names, and content hashes directly from a YOLO export.
def imageRows(dataset, hashes=True):
    rows = []
    for split, paths in dataset.splits.items():
        issues = []
        images, _ = splitFiles(dataset, split, paths, issues)
        if issues:
            raise DatasetError(f"Invalid {split} image paths in {dataset.yamlPath}.")
        for path in images:
            rows.append({"split": split, "path": path, "source": roboflowSuffix.sub("", path.stem),
                         "sha": sha256File(path), "hashes": fingerprint(path)[0] if hashes else []})
    return rows


# Combine close perceptual hashes and documented book links into conservative groups.
def findGroups(rows, protected):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(i, j):
        parent[root(j)] = root(i)

    def close(a, b):
        return a["sha"] == b["sha"] or min((a["hashes"][0] ^ h).bit_count() for h in b["hashes"]) <= 7

    for (i, first), (j, second) in combinations(enumerate(rows), 2):
        if close(first, second):
            join(i, j)
    bySource = defaultdict(list)
    for i, item in enumerate(rows):
        bySource[item["source"]].append(i)
    for indices in bySource.values():
        for i in indices[1:]:
            join(indices[0], i)
    for names in wxqKnownGroups:
        indices = [i for name in names for i in bySource[name]]
        for i in indices[1:]:
            join(indices[0], i)
    matches = defaultdict(set)
    for i, row in enumerate(rows):
        for item in protected:
            if close(row, item):
                matches[root(i)].add(item["split"])
    return [root(i) for i in range(len(rows))], matches


# Filter WXQ training photos and publish a separate, hash-checked dataset.
def prepare():
    verifyFrozen(base)
    frozen = loadJson(base / "freeze.json")
    if frozen is None or frozen["images"] != {"train": 100, "val": 30, "test": 30}:
        raise DatasetError("The expanded experiment requires the original 100/30/30 freeze.")
    freezeHash = sha256File(base / "freeze.json")
    if expanded.exists():
        audit = loadJson(expanded / "expansion.json")
        if not audit or audit["base_freeze_sha256"] != freezeHash:
            raise DatasetError("Existing expanded dataset does not match the original freeze.")
        for file, digest in audit["file_hashes"].items():
            if sha256File(expanded / file) != digest:
                raise DatasetError(f"Expanded dataset file changed: {file}")
        _, splitImages = trainingData(expanded / "data.yaml")
        if {s: len(files) for s, files in splitImages.items()} != {"train": 100 + audit["images_added"], "val": 30}:
            raise DatasetError("Expanded split sizes differ from the audited dataset.")
        print(f"Verified the expanded dataset with {audit['images_added']} added photos.", flush=True)
        return audit

    cv2.setNumThreads(2)
    primary = loadDataset(sources / "wxq")
    alternate = loadDataset(sources / "usedbook")
    for dataset, workspace, version in ((primary, "wxq-q7hqe", 3), (alternate, "usedbook", 1)):
        if dataset.roboflow.get("workspace") != workspace or dataset.roboflow.get("version") != version:
            raise DatasetError(f"Expected {workspace} v{version} at {dataset.yamlPath}.")
    rows = imageRows(primary)
    reference = {row["sha"]: row["path"] for row in imageRows(alternate, hashes=False)}
    protected = imageRows(loadDataset(base / "evaluation.yaml"))
    groups, overlaps = findGroups(rows, protected)
    sourceHeldout = {group for row, group in zip(rows, groups) if row["split"] != "train"}
    selected = {}
    results = []
    counts = Counter()
    rejected = Counter()
    for row, group in zip(rows, groups):
        path = row["path"]
        item = {"source": row["source"], "source_split": row["split"], "group": rows[group]["source"],
                "sha256": row["sha"], "usedbook_reference": row["sha"] in reference}
        try:
            if row["split"] != "train" or group in sourceHeldout:
                raise ValueError("WXQ held-out photo or related view")
            if overlaps[group]:
                raise ValueError("exact or perceptual match to frozen " + "/".join(sorted(overlaps[group])))
            if group in selected:
                raise ValueError("repeat photo or same-book group already represented")
            regions, ignored = readDamage(primary, path)
            alternative = readDamage(alternate, reference[row["sha"]], polygons=True)[0] if row["sha"] in reference else None
            mapped = mapDamage(regions, alternative)
            _, _, _, image = fingerprint(path)
            corners = findBook(image)
            if corners is not None and cv2.contourArea(corners) >= 0.45 * image.shape[0] * image.shape[1]:
                book, padded = fullFrameBoundary(image.shape, corners)
                height, width = image.shape[:2]
                inside = [acceptsPrediction(boxPolygon(np.asarray(b.xyxy) * [width, height, width, height]), book, padded)
                          for b in mapped]
                if not all(inside):
                    raise ValueError("damage box outside a large proposed book outline")
            selected[group] = (path, row, mapped)
            item.update(status="added", boxes=len(mapped), removed_metadata=ignored)
            counts.update(classes[b.classId] for b in mapped)
        except (ValueError, OSError) as error:
            item.update(status="rejected", reason=str(error))
            rejected[str(error)] += 1
        results.append(item)

    audit = {
        "base_freeze_sha256": freezeHash, "images_added": len(selected), "primary_photos": len(rows),
        "unique_primary_file_hashes": len({row["sha"] for row in rows}), "candidate_groups": len(set(groups)),
        "primary_mapping": primaryMap, "usedbook_corroboration": referenceMap,
        "rejection_counts": dict(rejected), "files": results,
        "external_boxes": {name: counts[name] for name in classes},
        "training_boxes": {name: frozen["classBoxes"]["train"][name] + counts[name] for name in classes},
        "limitations": [
            "The 640 px archive labels do not establish exhaustive defect coverage or physical-copy IDs.",
            "Perceptual and previously documented book groups can miss new angles of a copy and can group lookalikes.",
            "All ambiguous source damage disqualifies an image. Empty source labels are never used as negatives.",
            "UsedBook polygons are checked via their enclosing rectangles and require one-to-one spatial agreement.",
            "External images give limited class coverage. The original eight classes are retained.",
        ],
    }
    report.mkdir(parents=True, exist_ok=True)
    saveJson(report / "dataset-audit.json", audit)
    if not selected:
        raise DatasetError("No external photos passed the conservative checks.")
    with TemporaryDirectory(dir=expanded.parent, prefix=".expanded-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        hashes = {}
        # Copy approved photos and labels byte-for-byte. Training YAML exposes train and val only.
        for item in frozen["files"]:
            for key in ("image", "label"):
                relative = item[key]
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / relative, dest)
                hashes[relative] = sha256File(dest)
                if hashes[relative] != item[key + "Sha256"]:
                    raise DatasetError(f"Frozen file copy differs: {relative}")
        for path, row, labels in selected.values():
            name = "wxq_" + row["source"]
            rgb = stage / f"images/train/{name}{path.suffix.lower()}"
            label = stage / f"labels/train/{name}.txt"
            shutil.copyfile(path, rgb)
            if sha256File(rgb) != row["sha"]:
                raise DatasetError(f"External photo changed during preparation: {path.name}")
            yolo = [yoloRow(box) for box in labels]
            for line in yolo:
                parseBox(line, dict(enumerate(classes)))
            label.write_text("\n".join(yolo) + "\n", encoding="utf-8")
            for file in (rgb, label):
                hashes[file.relative_to(stage).as_posix()] = sha256File(file)
        writeDataYaml(stage / "data.yaml", classes, ("train", "val"))
        shutil.copyfile(base / "evaluation.yaml", stage / "evaluation.yaml")
        _, splitImages = trainingData(stage / "data.yaml")
        if {s: len(files) for s, files in splitImages.items()} != {"train": 100 + len(selected), "val": 30}:
            raise DatasetError("Expanded training and validation counts do not match the audited files.")
        for name in ("data.yaml", "evaluation.yaml"):
            hashes[name] = sha256File(stage / name)
        audit["file_hashes"] = hashes
        saveJson(stage / "expansion.json", audit)
        stage.rename(expanded)
    saveJson(report / "dataset-audit.json", audit)
    print(f"Added {len(selected)} WXQ photos. Rejected {sum(rejected.values())}. Reasons: {dict(rejected)}", flush=True)
    return audit


# Count class-level matches at the same fixed cutoffs using saved validation predictions.
def fixedClassRows(key):
    detections = loadJson(report / (key + "-val") / "detection-counts.json")
    if detections is None:
        raise DatasetError(f"Saved validation detections are missing for {key}.")
    frames = detections["images"]
    rows = []
    for threshold in thresholds:
        counts = [Counter(tp=0, fp=0, fn=0) for _ in classes]
        for frame in frames:
            targets = [(b["class_id"], boxPolygon(b["xyxy"])) for b in frame["targets"]]
            preds = [{"class": p["class_id"], "original": boxPolygon(p["xyxy"])}
                     for p in frame["predictions"] if p["score"] >= threshold]
            matched, missed = matchPredictions(preds, targets)
            for i, pred in enumerate(preds):
                counts[pred["class"]]["tp" if i in matched else "fp"] += 1
            for i in missed:
                counts[targets[i][0]]["fn"] += 1
        for name, counter in zip(classes, counts):
            rows.append({"model": key, "confidence": threshold, "class": name, **metrics(counter)})
    return rows


# Run the matched A1 configuration and evaluate both checkpoints on the same validation data.
def runExperiment(audit):
    run = loadJson(baseRun / "run.json")
    if run is None:
        raise DatasetError("The original A1 run record is missing.")
    weights = projectRoot / run["weights"]
    if sha256File(weights) != run["weights_sha256"]:
        raise DatasetError("The pretrained weights differ from A1.")
    params = run["training"]
    newRun = incRun / "baseline"
    if not (newRun / "run.json").exists():
        if newRun.exists():
            raise DatasetError("An unfinished expanded run already exists. Preserve it before retrying.")
        newRun = trainModel(argparse.Namespace(dataset=expanded / "data.yaml", weights=weights,
                                                outputDir=incRun, device=str(params["device"]), smoke=False,
                                                batch=params["batch"], imgsz=params["imgsz"],
                                                seed=params["seed"], epochs=params["epochs"]))
    trained = loadJson(newRun / "run.json")
    if (trained is None or trained["training"] != params or trained["weights_sha256"] != run["weights_sha256"]
            or trained["dataset"] != (expanded / "data.yaml").relative_to(projectRoot).as_posix()
            or trained["images_per_split"]["train"] != 100 + audit["images_added"]):
        raise DatasetError("The expanded run did not match A1 settings and expected expanded dataset.")
    val = expanded / "data.yaml"
    compare = {}
    for key, model in (("a1", baseRun), ("expanded", newRun)):
        compare[key] = score(val, model / "weights/best.pt", "val", 640, params["batch"],
                             str(params["device"]), report / (key + "-val"))
    classRows = [row for key in compare for row in fixedClassRows(key)]
    writeCsv(report / "per-class-at-cutoffs.csv", tuple(classRows[0]), classRows)
    verifyFrozen(base)
    saveJson(report / "comparison.json", compare)
    headings = [
        "# Automated external training experiment", "",
        f"Added **{audit['images_added']}** independent candidate photos to the 100 approved training photos. "
        f"The export had {audit['primary_photos']} files across {audit['candidate_groups']} screened photo or book groups. "
        f"The filters rejected {sum(audit['rejection_counts'].values())} files. "
        "Both models used the same 30-image validation set. Test images were unused for evaluation.", "",
        "## Dataset", "", "| Class | Added boxes | Combined training boxes |", "| --- | ---: | ---: |",
    ]
    headings.extend(f"| {name} | {audit['external_boxes'][name]} | {audit['training_boxes'][name]} |" for name in classes)
    headings.extend(["", "| Rejection reason | Images |", "| --- | ---: |"])
    headings.extend(f"| {reason} | {n} |" for reason, n in sorted(audit["rejection_counts"].items(), key=lambda pair: -pair[1]))
    headings.extend(["", *[f"- {line}" for line in audit["limitations"]],
                     "", "Sources [WXQ v3](https://universe.roboflow.com/wxq-q7hqe/damaged-books-yaizf/dataset/3) "
                     "and [UsedBook v1](https://universe.roboflow.com/usedbook/damaged-books-g5khm/dataset/1).",
                     "", "## Validation", "",
                     "| Model | mAP@50 | mAP@50–95 | YOLO precision | YOLO recall |",
                     "| --- | ---: | ---: | ---: | ---: |"])
    for key, result in compare.items():
        headings.append(f"| {key} | " + " | ".join(percent(result["overall"][name])
                          for name in ("map50", "map50_95", "precision", "recall")) + " |")
    headings.extend(["", "YOLO precision and recall use its best mean-F1 point.",
                     "", "| Model | Confidence | Correct | FP / image | Missed | Precision | Recall | Below 16 px |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, result in compare.items():
        for confidence, values in result["fixed_threshold"].items():
            small = list(result["size_recall"][confidence].values())[:2]
            tiny = f"{sum(x['matched'] for x in small)} / {sum(x['total'] for x in small)}"
            headings.append(f"| {key} | {confidence} | {values['tp']} | {values['fp'] / 30:.2f} | {values['fn']} | "
                            f"{percent(values['precision'])} | {percent(values['recall'])} | {tiny} |")
    delta = 100 * (compare["expanded"]["overall"]["map50_95"] - compare["a1"]["overall"]["map50_95"])
    headings.extend(["", f"Validation mAP@50–95 changed by **{delta:+.2f} percentage points**. "
                     "This comparison uses one seed and 30 validation photos. The training set changes in size, source, "
                     "and class mix together, so the result describes this expansion. "
                     "At the same epoch count, the larger split also uses more optimizer steps.", "",
                     "[Per-image dataset audit](dataset-audit.json) · [A1 per-class validation](a1-val/per_class.csv) · "
                     "[Expanded per-class validation](expanded-val/per_class.csv) · "
                     "[Per-class counts at both cutoffs](per-class-at-cutoffs.csv) · [Size bins and raw counts](comparison.json)",
                     "", "[Training curves](../../../models/baseline/expanded-v1-640/baseline/results.png) · "
                     "[Confusion matrix](../../../models/baseline/expanded-v1-640/baseline/confusion_matrix.png) · "
                     "[Epoch metrics](../../../models/baseline/expanded-v1-640/baseline/results.csv) · "
                     "[Best weights](../../../models/baseline/expanded-v1-640/baseline/weights/best.pt)", ""])
    if compare["expanded"]["fixed_threshold"]["0.25"]["recall"] < 0.50:
        frozen = loadJson(base / "freeze.json")
        if frozen is None:
            raise DatasetError("The original freeze record is missing.")
        frozenValidation = frozen["classBoxes"]["val"]
        reduced = {
            "annotations": ("annotations",), "material_damage": ("chip", "nick", "tear"),
            "crease": ("crease",), "mark": ("mark",), "discoloration": ("spot", "stain"),
        }
        headings.extend(["", "## Separate five-class experiment", "",
                         "The expanded model still misses most validation defects at confidence 0.25. "
                         "A separate pilot can test whether grouping visually similar labels helps. "
                         "Preserve the existing eight-class dataset and apply this same mapping to fresh training and validation copies.",
                         "", "| New class | Original classes | Training boxes | Validation boxes |", "| --- | --- | ---: | ---: |"])
        for name, old in reduced.items():
            trainBoxes = sum(audit["training_boxes"][value] for value in old)
            valBoxes = sum(frozenValidation[value] for value in old)
            headings.append(f"| {name} | {', '.join(old)} | {trainBoxes} | {valBoxes} |")
        headings.extend(["", "The mapping merges material breaks and losses, and groups localized and broader discoloration. "
                         "Reader-added annotations, creases, and marks retain their meanings. Keep the same 136/30 photos, "
                         "seed, initialization, resolution, batch, and epochs. For a fair reference, remap the eight-class model’s "
                         "validation predictions to the same taxonomy and apply class-aware suppression after remapping. "
                         "Keep the test set reserved. The pilot changes no current labels or model weights.", ""])
    (report / "report.md").write_text("\n".join(headings), encoding="utf-8")



# Remap the expanded training and validation labels into a separate five-class dataset.
def prepareFiveClass():
    audit = prepare()
    sourceDataset = loadDataset(expanded / "data.yaml")
    sourceFreeze = sha256File(expanded / "expansion.json")
    if fiveClassDataset.exists():
        saved = loadJson(fiveClassDataset / "five-class.json")
        if not saved or saved["source_manifest_sha256"] != sourceFreeze:
            raise DatasetError("Existing five-class dataset does not match the expanded source.")
        for file, digest in saved["file_hashes"].items():
            if sha256File(fiveClassDataset / file) != digest:
                raise DatasetError(f"Five-class dataset file changed: {file}")
        _, images = trainingData(fiveClassDataset / "data.yaml")
        if {s: len(paths) for s, paths in images.items()} != saved["images"]:
            raise DatasetError("Five-class split sizes differ from the manifest.")
        return saved

    hashes = {}
    boxCounts = {}
    imageCounts = {}
    with TemporaryDirectory(dir=fiveClassDataset.parent, prefix=".five-class-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for split in ("train", "val"):
            paths, _ = splitFiles(sourceDataset, split, sourceDataset.splits[split], [])
            counts = Counter({name: 0 for name in fiveNames})
            imageCounts[split] = len(paths)
            for photo in paths:
                relative = photo.relative_to(expanded)
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(photo, dest)
                hashes[relative.as_posix()] = sha256File(dest)
                if hashes[relative.as_posix()] != audit["file_hashes"][relative.as_posix()]:
                    raise DatasetError(f"Source photo changed during remapping: {relative}")
                sourceLabel = labelFor(photo, expanded)
                labelPath = sourceLabel.relative_to(expanded)
                if sha256File(sourceLabel) != audit["file_hashes"][labelPath.as_posix()]:
                    raise DatasetError(f"Source label changed during remapping: {labelPath}")
                destLabel = stage / labelPath
                destLabel.parent.mkdir(parents=True, exist_ok=True)
                rows = []
                for row in sourceLabel.read_text(encoding="utf-8-sig").splitlines():
                    if not row.strip():
                        continue
                    box = parseBox(row, sourceDataset.names)
                    newId = fiveMapping[box.classId]
                    rows.append(yoloRow(Box(newId, box.xyxy)))
                    counts[fiveNames[newId]] += 1
                destLabel.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
                hashes[labelPath.as_posix()] = sha256File(destLabel)
            boxCounts[split] = dict(counts)
        writeDataYaml(stage / "data.yaml", list(fiveNames), ("train", "val"))
        _, images = trainingData(stage / "data.yaml")
        if {s: len(paths) for s, paths in images.items()} != {"train": 136, "val": 30}:
            raise DatasetError("The five-class dataset must use the 136 training and 30 validation photos.")
        hashes["data.yaml"] = sha256File(stage / "data.yaml")
        saved = {"source_manifest_sha256": sourceFreeze, "images": imageCounts, "boxes": boxCounts,
                 "class_mapping": dict(zip(classes, (fiveNames[i] for i in fiveMapping))), "file_hashes": hashes}
        saveJson(stage / "five-class.json", saved)
        stage.rename(fiveClassDataset)
    return saved


# Train one matched YOLOv8n model or reuse its completed and verified run.
def trainFiveClass():
    run = loadJson(incRun / "baseline/run.json")
    if run is None:
        raise DatasetError("The existing expanded eight-class run is required.")
    params = run["training"]
    if (params["imgsz"], params["seed"], params["batch"], params["epochs"]) != (640, 42, 8, 50):
        raise DatasetError("The source run does not have the expected 640 px, seed 42, batch 8, 50 epoch settings.")
    weights = projectRoot / run["weights"]
    if sha256File(weights) != run["weights_sha256"]:
        raise DatasetError("Pretrained weights differ from the existing run.")
    completed = fiveClassRun / "baseline"
    if not (completed / "run.json").exists():
        if completed.exists():
            raise DatasetError("An unfinished five-class run already exists. Preserve it before retrying.")
        completed = trainModel(argparse.Namespace(dataset=fiveClassDataset / "data.yaml", weights=weights,
                                                   outputDir=fiveClassRun, device=str(params["device"]), smoke=False,
                                                   batch=params["batch"], imgsz=params["imgsz"],
                                                   seed=params["seed"], epochs=params["epochs"]))
    trained = loadJson(completed / "run.json")
    if (trained is None or trained["training"] != params or trained["weights_sha256"] != run["weights_sha256"]
            or trained["dataset_yaml_sha256"] != sha256File(fiveClassDataset / "data.yaml")
            or trained["images_per_split"] != {"train": 136, "val": 30}):
        raise DatasetError("The five-class run does not match the requested settings.")
    return completed / "weights/best.pt"



# Evaluate both trainings with one five-class taxonomy and describe localization separately.
def compareFiveClass(manifest, weights):
    output = reports / "expanded-five-v1"
    val = fiveClassDataset / "data.yaml"
    oldWeights = incRun / "baseline/weights/best.pt"
    oldRun = loadJson(incRun / "baseline/run.json")
    if oldRun is None:
        raise DatasetError("The expanded eight-class training record is missing.")
    device = str(oldRun["training"]["device"])
    results = {}
    for key, model, names, mapping in (("remapped-eight", oldWeights, classes, fiveMapping),
                                       ("trained-five", weights, fiveNames, tuple(range(len(fiveNames))))):
        results[key] = scoreTaxonomy(val, model, names, mapping, fiveNames, device, output / key)
    before, after = results["remapped-eight"], results["trained-five"]
    if before["images"] != after["images"] or [row["image"] for row in before["frames"]] != [row["image"] for row in after["frames"]]:
        raise DatasetError("The classifiers did not use the same validation photographs.")
    drawTaxonomyExamples(val, before, after, fiveNames, output / "validation-examples.jpg")
    saveJson(output / "comparison.json", {"settings": {"image_size": 640, "nms_iou": 0.70, "max_detections": 300,
                                                      "cutoffs": list(thresholds), "ap_ious": "0.50:0.05:0.95"},
                                        "dataset_manifest_sha256": sha256File(fiveClassDataset / "five-class.json"),
                                        "mapping": manifest["class_mapping"], "models": results})
    writeFiveClassReport(output, manifest, results)
    prepareFiveClass()
    print(f"Five-class validation comparison: {output / 'report.md'}")


# Summarize validation accuracy, class-agnostic localization, rare sizes, and artifacts.
def writeFiveClassReport(output, manifest, results):
    lines = [
        "# Five-class book defect experiment", "",
        "Both models used the same 30 approved validation photos and 98 remapped boxes. "
        "The new YOLOv8n trained on the same 136 photos as the expanded eight-class model for 50 epochs at 640 px, "
        "with batch 8, seed 42, and the same pretrained initialization. The held-out test set was reserved.", "",
        "| Five-class label | Original labels | Train boxes | Validation boxes |", "| --- | --- | ---: | ---: |",
    ]
    for name in fiveNames:
        original = ", ".join(old for old, new in manifest["class_mapping"].items() if new == name)
        lines.append(f"| {name} | {original} | {manifest['boxes']['train'][name]} | {manifest['boxes']['val'][name]} |")
    lines.extend(["", "Predictions use square 640 px inputs and native per-class NMS at IoU 0.70. "
                  "After mapping class IDs, both models use class-aware NMS again at IoU 0.70 and keep up to 300 detections. "
                  "Both AP scores use confidence-sorted one-to-one matches from IoU 0.50 through 0.95. "
                  "The separate one-class AP pass suppresses detections across all classes before scoring.", "",
                  "| Model | mAP@50 | mAP@50–95 | Mean precision | Mean recall | One-class AP@50 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for key, result in results.items():
        cells = [percent(result["overall"][k]) for k in ("map50", "map50_95", "precision", "recall", "one_class_ap50")]
        lines.append(f"| {key} | {' | '.join(cells)} |")
    lines.extend(["", "| Label | Remapped eight AP@50 | Trained five AP@50 |", "| --- | ---: | ---: |"])
    for name in fiveNames:
        cells = [percent(result["per_class"][name]["map50"]) for result in results.values()]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend(["", "Mean precision and recall use YOLO's best mean-F1 point. Fixed-cutoff rates below pool boxes.",
                  "", "| Model | Cutoff | Correct | FP per image | Missed | Precision | Recall | Class-agnostic recall at IoU .50 / .30 | Wrong class among located |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, result in results.items():
        for cutoff, values in result["thresholds"].items():
            lines.append(f"| {key} | {cutoff} | {values['tp']} | {values['fp_per_image']:.2f} | {values['fn']} | "
                         f"{percent(values['precision'])} | {percent(values['recall'])} | "
                         f"{percent(values['localization_recall'])} / {percent(values['localization_recall_at_30'])} | "
                         f"{values['wrong_class']} / {values['localized']} |")
    lines.extend(["", "Class-agnostic recall counts one matched physical region regardless of predicted class. "
                  "The confusion matrices use those same class-agnostic IoU 0.50 assignments at confidence 0.25.",
                  "", "| Model | Cutoff | Short side at 640 (px) | Correct / total | Localized / total |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for key, result in results.items():
        for cutoff, bins in result["size_bins"].items():
            for size, count in bins.items():
                lines.append(f"| {key} | {cutoff} | {size} | {count['correct']} / {count['total']} | "
                             f"{count['localized']} / {count['total']} |")
    lines.extend(["", "## Interpreting the result", ""])
    old = results["remapped-eight"]
    new = results["trained-five"]
    before = old["thresholds"]["0.25"]
    after = new["thresholds"]["0.25"]
    delta = 100 * (new["overall"]["map50_95"] - old["overall"]["map50_95"])
    with (fiveClassRun / "baseline/results.csv").open(encoding="utf-8", newline="") as file:
        epochs = list(DictReader(file))
    first, last = epochs[0], epochs[-1]
    trainLoss = " to ".join(f"{float(row['train/box_loss']):.2f}" for row in (first, last))
    valLoss = " to ".join(f"{float(row['val/box_loss']):.2f}" for row in (first, last))
    lines.extend([
        f"At confidence 0.25, the mapped eight-class model located {before['localized']} of 98 boxes, "
        f"of which {before['wrong_class']} had a different class in the spatial assignment. "
        f"The five-class model located {after['localized']} of 98, with {after['wrong_class']} class disagreements. "
        f"Five-class mAP@50–95 changed by {delta:+.2f} percentage points.",
        "",
        f"Among the {before['physical_targets']} physical-damage boxes, excluding reader-added markings, "
        f"the mapped model localized {before['physical_localized']} and classified {before['physical_correct']} correctly. "
        f"The five-class model localized {after['physical_localized']} and classified {after['physical_correct']} correctly.",
        "",
        "These are single-seed results on 30 images. The same box geometry, augmentation settings, data split, "
        "and post-processing were used. One-class AP measures how much spatial detection survives without class identity.",
        "The IoU 0.30 check helps distinguish loose box placement from defects that received no usable prediction at the cutoff.",
        "",
        "## Localization and training checks",
        "",
        f"The five-class model localized {new['thresholds']['0.001']['localized']} boxes at confidence 0.001 "
        f"and {after['localized']} at 0.25. Relaxing overlap to IoU 0.30 at 0.25 recovered "
        f"{after['localized_at_30'] - after['localized']} more boxes. "
        "The low cutoff also produced a large false-positive burden, so the confidence gap alone cannot establish a useful operating point.",
        "",
        f"Training box loss fell from {trainLoss} across the 50 epochs, while validation box loss changed from {valLoss}. "
        "The training fit improved with little corresponding change in validation box loss. "
        "The one-class AP row is a localization-only probe using the existing checkpoints. "
        "A separately trained damage-versus-background model would test whether the training objective, rather than prediction remapping, "
        "improves localization on the same photos.",
        "",
        "[Raw metrics and per-class AP](comparison.json) · [Three validation examples at 0.25](validation-examples.jpg) · "
        "[Mapped eight-class confusion matrix](remapped-eight/confusion_matrix.png) · "
        "[Five-class confusion matrix](trained-five/confusion_matrix.png)",
        "",
        "[Training curves](../../../models/baseline/expanded-five-v1-640/baseline/results.png) · "
        "[Epoch metrics](../../../models/baseline/expanded-five-v1-640/baseline/results.csv) · "
        "[Best weights](../../../models/baseline/expanded-five-v1-640/baseline/weights/best.pt)", "",
    ])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


# Run just the integrity checks or complete the matched training and validation experiment.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--five-class", action="store_true", help="Run the separate five-class experiment.")
    args = parser.parse_args()
    try:
        if args.five_class:
            manifest = prepareFiveClass()
            if not args.prepare_only:
                compareFiveClass(manifest, trainFiveClass())
        else:
            audit = prepare()
            if not args.prepare_only:
                runExperiment(audit)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
