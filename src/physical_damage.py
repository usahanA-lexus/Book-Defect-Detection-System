
"""Train and compare full-frame and tiled physical-damage detectors."""

# Functions in this file
# - sourcePhotos(), verifyStage(), prepareFull(), windows(), fullyInside(), trainingViews()
# - tileLabel(), prepareTiles(), trainBinary(), inferenceViews(), detectSource()
# - evaluateBinary(), curve(), auditProjectedSizes(), compareBinary(), writeBinaryReport(), main()

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from src.annotation_review import classes, loadJson, saveJson
from src.book_region import acceptsPrediction, boxPolygon, openPhoto
from src.compare_curated import drawTaxonomyExamples, percent, sizeLabels, taxonomyMatches
from src.dataset_format import DatasetError, loadDataset, sha256File
from src.dataset_inspection import Box, labelFor, parseBox, splitFiles
from src.expand_dataset import expanded, incRun, prepare, reports, modelRoot
from src.evaluate import metrics
from src.preprocess import writeDataYaml, yoloRow
from src.train import pickDevice, trainModel, trainingData


binaryNames = ("physical_damage",)
cutoffs = (0.001, 0.05, 0.10, 0.25)
fullData = expanded.parent / "physical_damage_b1_v1"
tileData = expanded.parent / "physical_damage_b2_v1"
fullRun = modelRoot / "physical-b1-640"
tileRun = modelRoot / "physical-b2-640"
output = reports / "physical-b1-b2"


# Read the approved source geometry and keep each box's original label for evaluation slices.
def sourcePhotos():
    audit = prepare()
    dataset = loadDataset(expanded / "data.yaml")
    if tuple(dataset.names.values()) != tuple(classes) or dataset.splits["test"]:
        raise DatasetError("The source must be the eight-class training and validation dataset.")
    sources = {}
    for split in ("train", "val"):
        paths, _ = splitFiles(dataset, split, dataset.splits[split], [])
        records = []
        for photo in paths:
            relative = photo.relative_to(expanded).as_posix()
            label = labelFor(photo, expanded)
            rows = [row for row in label.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
            boxes = [parseBox(row, dataset.names) for row in rows]
            physical = [(row, box) for row, box in zip(rows, boxes) if dataset.names[box.classId] != "annotations"]
            records.append({
                "image": photo, "image_rel": relative, "sha": audit["file_hashes"][relative],
                "label_rel": label.relative_to(expanded).as_posix(), "physical": physical,
                "verified_empty": not rows and not photo.stem.startswith("wxq_"),
            })
        sources[split] = records
    if {s: len(value) for s, value in sources.items()} != {"train": 136, "val": 30}:
        raise DatasetError("Expected 136 training and 30 validation photos.")
    if sum(len(row["physical"]) for row in sources["val"]) != 91:
        raise DatasetError("The approved validation set must have 91 physical-damage boxes.")
    return sources, sha256File(expanded / "expansion.json")


# Verify versioned files and ensure YOLO only sees the two intended splits.
def verifyStage(path, sourceHash):
    manifest = loadJson(path / "manifest.json")
    if manifest is None or manifest["source_expansion_sha256"] != sourceHash:
        raise DatasetError(f"Dataset source differs from the recorded version at {path}.")
    for name, digest in manifest["files"].items():
        if sha256File(path / name) != digest:
            raise DatasetError(f"Dataset file changed: {path / name}")
    dataset, splits = trainingData(path / "data.yaml")
    if dataset.splits["test"] or tuple(dataset.names.values()) != binaryNames:
        raise DatasetError("Use the physical-damage taxonomy and train/validation only.")
    if {split: len(files) for split, files in splits.items()} != manifest["images"]:
        raise DatasetError(f"Unexpected split sizes at {path}.")
    return manifest


# Copy the full images and relabel the original box coordinate tokens without rounding.
def prepareFull(sources, sourceHash):
    if fullData.exists():
        return verifyStage(fullData, sourceHash)
    with TemporaryDirectory(dir=fullData.parent, prefix=".physical-full-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        hashes = {}
        for records in sources.values():
            for row in records:
                dest = stage / row["image_rel"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(row["image"], dest)
                if sha256File(dest) != row["sha"]:
                    raise DatasetError(f"Photo changed while copying: {dest.name}")
                label = stage / row["label_rel"]
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("".join("0 " + " ".join(line.split()[1:]) + "\n" for line, _ in row["physical"]),
                                 encoding="utf-8")
                hashes[row["image_rel"]] = row["sha"]
                hashes[row["label_rel"]] = sha256File(label)
        writeDataYaml(stage / "data.yaml", list(binaryNames), ("train", "val"))
        hashes["data.yaml"] = sha256File(stage / "data.yaml")
        manifest = {
            "source_expansion_sha256": sourceHash, "files": hashes,
            "images": {s: len(rows) for s, rows in sources.items()},
            "boxes": {s: sum(len(row["physical"]) for row in rows) for s, rows in sources.items()},
            "empty_after_mapping": {s: sum(not row["physical"] for row in rows) for s, rows in sources.items()},
            "original_labels": {name: (None if name == "annotations" else binaryNames[0]) for name in classes},
        }
        saveJson(stage / "manifest.json", manifest)
        verifyStage(stage, sourceHash)
        stage.rename(fullData)
    print(f"Prepared full-frame dataset at {fullData}.", flush=True)
    return manifest



# Lay out overlapping square windows, anchoring the last window on the source edge.
def windows(width, height, size):
    tileW, tileH = min(size, width), min(size, height)
    step = int(size * 0.75)
    xs = sorted(set([*range(0, width - tileW + 1, step), width - tileW]))
    ys = sorted(set([*range(0, height - tileH + 1, step), height - tileH]))
    return [(x, y, x + tileW, y + tileH) for y in ys for x in xs]


# Audit the source boxes that touch a crop and reject any partially visible box.
def fullyInside(window, boxes):
    x1, y1, x2, y2 = window
    inside = set()
    for i, rect in enumerate(boxes):
        a, b, c, d = rect
        if min(x2, c) - max(x1, a) <= 1e-6 or min(y2, d) - max(y1, b) <= 1e-6:
            continue
        if a < x1 - 1e-6 or b < y1 - 1e-6 or c > x2 + 1e-6 or d > y2 + 1e-6:
            return None
        inside.add(i)
    return inside


# Select compact positive crops that cover every known box and keep approved backgrounds.
def trainingViews(width, height, boxes, verifiedEmpty):
    frame = (0, 0, width, height)
    if not len(boxes):
        if verifiedEmpty:
            w, h = min(width, 1024), min(height, 1024)
            x, y = (width - w) // 2, (height - h) // 2
            return [((x, y, x + w, y + h), set(), "verified_background")]
        return []
    needed = set(range(len(boxes)))
    views = []
    visited = set()
    for size in (1024, 2048):
        options = []
        for rect in windows(width, height, size):
            if rect in visited or rect == frame:
                continue
            visited.add(rect)
            inside = fullyInside(rect, boxes)
            if inside:
                centerX, centerY = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
                distance = sum(abs((boxes[i][0] + boxes[i][2]) / 2 - centerX)
                               + abs((boxes[i][1] + boxes[i][3]) / 2 - centerY) for i in inside)
                options.append((rect, inside, distance))
        while needed and options:
            rect, inside, _ = max(options, key=lambda option: (len(option[1] & needed), -option[2]))
            if not (inside & needed):
                break
            views.append((rect, inside, f"tile_{size}"))
            needed -= inside
        if not needed:
            break
    if needed:
        views.append((frame, set(range(len(boxes))), "full_context"))
    return views


# Convert source pixels into valid full-box tile labels and verify the inverse geometry.
def tileLabel(rect, window):
    x, y, right, bottom = window
    width, height = right - x, bottom - y
    a, b, c, d = rect
    corners = ((a - x) / width, (b - y) / height, (c - x) / width, (d - y) / height)
    clean = tuple(min(1.0, max(0.0, value)) for value in corners)
    line = yoloRow(Box(0, (clean[0], clean[1], clean[2], clean[3])))
    saved = parseBox(line, {0: binaryNames[0]})
    projected = np.asarray(saved.xyxy) * [width, height, width, height] + [x, y, x, y]
    if np.max(np.abs(projected - rect)) > 1e-4:
        raise DatasetError("Tile coordinates do not round-trip to the source annotation.")
    return line


# Publish a tile dataset with whole-source validation and a complete tile provenance ledger.
def prepareTiles(sources, sourceHash):
    if tileData.exists():
        return verifyStage(tileData, sourceHash)
    verifyStage(fullData, sourceHash)
    hashes = {}
    records = []
    kinds = Counter()
    physicalTargets = 0
    skipped = Counter()
    with TemporaryDirectory(dir=tileData.parent, prefix=".physical-tile-") as temp:
        stage = Path(temp) / "data"
        (stage / "images/train").mkdir(parents=True)
        (stage / "labels/train").mkdir(parents=True)
        for row in sources["val"]:
            for key in ("image_rel", "label_rel"):
                relative = row[key]
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fullData / relative, dest)
                hashes[relative] = sha256File(dest)
        for row in sources["train"]:
            origin = row["image"]
            with Image.open(origin) as image:
                width, height = image.size
                boxes = np.array([box.xyxy for _, box in row["physical"]], dtype=float).reshape(-1, 4)
                boxes *= [width, height, width, height]
                views = trainingViews(width, height, boxes, row["verified_empty"])
                if not views:
                    skipped["no verified physical positives or clean full-image label"] += 1
                physicalTargets += len(boxes)
                covered = set()
                for i, (window, inside, kind) in enumerate(views):
                    name = f"{origin.stem}_view{i:02d}"
                    imagePath, labelPath = stage / f"images/train/{name}.jpg", stage / f"labels/train/{name}.txt"
                    if window == (0, 0, width, height) and origin.suffix.lower() in (".jpg", ".jpeg"):
                        shutil.copyfile(origin, imagePath)
                    else:
                        image.crop(window).convert("RGB").save(imagePath, quality=96, subsampling=0)
                    lines = [tileLabel(boxes[j], window) for j in sorted(inside)]
                    labelPath.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
                    for path in (imagePath, labelPath):
                        hashes[path.relative_to(stage).as_posix()] = sha256File(path)
                    records.append({"source": row["image_rel"], "source_sha256": row["sha"], "window": window,
                                    "kind": kind, "image": imagePath.relative_to(stage).as_posix(),
                                    "source_box_indices": sorted(inside)})
                    covered.update(inside)
                    kinds[kind] += 1
                if covered != set(range(len(boxes))):
                    raise DatasetError(f"Tile dataset omitted a physical-damage annotation from {origin.name}.")
        writeDataYaml(stage / "data.yaml", list(binaryNames), ("train", "val"))
        hashes["data.yaml"] = sha256File(stage / "data.yaml")
        manifest = {"source_expansion_sha256": sourceHash, "files": hashes, "images": {"train": len(records), "val": 30},
                    "source_train_photos": len({row["source"] for row in records}), "types": dict(kinds),
                    "unique_physical_train_boxes": physicalTargets,
                    "training_box_exposures": sum(len(row["source_box_indices"]) for row in records),
                    "skipped_source_photos": dict(skipped), "tiles": records, "regular_overlap": 0.25}
        saveJson(stage / "manifest.json", manifest)
        verifyStage(stage, sourceHash)
        stage.rename(tileData)
    print(f"Prepared {len(records)} tiled training views with {physicalTargets} source physical boxes. {dict(kinds)}", flush=True)
    return manifest


# Train with existing settings and use the final epoch for both models without validation selection bias.
def trainBinary(data, runRoot, manifest):
    reference = loadJson(incRun / "baseline/run.json")
    if reference is None:
        raise DatasetError("The matched reference training record is required.")
    config = reference["training"]
    if (config["imgsz"], config["seed"], config["batch"], config["epochs"]) != (640, 42, 8, 50):
        raise DatasetError("The reference training settings differ from the planned comparison.")
    pretrained = Path(reference["weights"])
    if not pretrained.is_absolute():
        pretrained = incRun.parents[2] / pretrained
    if sha256File(pretrained) != reference["weights_sha256"]:
        raise DatasetError("Pretrained checkpoint differs from the reference run.")
    run = runRoot / "baseline"
    if not (run / "run.json").exists():
        if run.exists():
            raise DatasetError(f"An unfinished run exists at {run}.")
        run = trainModel(argparse.Namespace(dataset=data / "data.yaml", weights=pretrained, outputDir=runRoot,
                                             smoke=False, epochs=50, imgsz=640, batch=8, seed=42,
                                             device=str(config["device"])))
    record = loadJson(run / "run.json")
    last = run / "weights/last.pt"
    if (record is None or record["training"] != config or record["images_per_split"] != manifest["images"]
            or record["weights_sha256"] != reference["weights_sha256"]
            or record["dataset_yaml_sha256"] != sha256File(data / "data.yaml") or not last.is_file()):
        raise DatasetError(f"The run at {run} does not match the planned experiment.")
    return last, str(config["device"])



# Include regular tiles, larger windows and one context frame, with no label-dependent inference crops.
def inferenceViews(width, height, tiled):
    full = (0, 0, width, height)
    if not tiled:
        return [full]
    return list(dict.fromkeys(windows(width, height, 1024) + windows(width, height, 2048) + [full]))


# Predict on native windows, translate detections to source space, and suppress cross-window duplicates.
def detectSource(model, image, tiled, device, *, views=None, nmsIou=0.70, region=None,
                 imgsz=640, augment=False, flip=False):
    import torch
    from torchvision.ops import nms

    height, width = image.shape[:2]
    if views is None:
        views = inferenceViews(width, height, tiled)
    coordinates, probabilities = [], []
    for i in range(0, len(views), 8):
        batch = views[i:i + 8]
        crops = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in batch]
        if flip:
            crops = [np.ascontiguousarray(crop[:, ::-1]) for crop in crops]
        predictions = model.predict(crops, imgsz=imgsz, rect=False, conf=cutoffs[0], iou=0.70, max_det=3000,
                                    device=device, verbose=False, augment=augment)
        for result, (x1, y1, x2, _) in zip(predictions, batch):
            xy = result.boxes.xyxy.cpu()
            if flip:
                xy = torch.stack((x2 - x1 - xy[:, 2], xy[:, 1], x2 - x1 - xy[:, 0], xy[:, 3]), dim=1)
            coordinates.append(xy + xy.new_tensor([x1, y1, x1, y1]))
            probabilities.append(result.boxes.conf.cpu())
    xy = torch.cat(coordinates)
    scores = torch.cat(probabilities)
    raw = len(xy)
    if region is not None:
        book, padded = region
        keep = torch.as_tensor([acceptsPrediction(boxPolygon(box), book, padded) for box in xy.tolist()], dtype=torch.bool)
        xy, scores = xy[keep], scores[keep]
    active = nms(xy, scores, nmsIou)[:300]
    return xy[active], scores[active], len(views), raw


# Score original validation boxes, retaining their former class only for diagnostic recall slices.
def evaluateBinary(weights, validation, device, mode, tiled, details, *, predict=None, cutoffs=cutoffs,
                   outputRoot=output, keepPredictions=False, classNames=classes, loadImage=None):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ConfusionMatrix, ap_per_class, box_iou

    model = YOLO(str(weights))
    if model.task != "detect" or model.names != {0: binaryNames[0]}:
        raise DatasetError("Expected a one-class physical-damage checkpoint.")
    samples = []
    frames = []
    truthClasses = [name for name in classNames if name != "annotations"]
    slices = (*truthClasses, *sizeLabels)
    byCutoff = {str(c): Counter(tp=0, fp=0, fn=0) for c in cutoffs}
    bySlice = {str(c): {name: Counter(total=0, matched=0) for name in slices} for c in cutoffs}
    apIous = np.linspace(0.50, 0.95, 10)
    elapsed = []
    windowCounts = []
    rawCount = 0
    mergedCount = 0
    destination = outputRoot / mode
    destination.mkdir(parents=True, exist_ok=True)
    deviceId = pickDevice(device)
    confusion = ConfusionMatrix(names={0: binaryNames[0]}, task="detect")
    def readSource(source):
        return openPhoto(source["image"]) if loadImage is None else loadImage(source)

    def predictSource(image, source):
        if predict is None:
            return detectSource(model, image, tiled, deviceId)
        return predict(model, image, deviceId, source)

    predictSource(readSource(validation[0]), validation[0])
    for source in validation:
        image = readSource(source)
        height, width = image.shape[:2]
        xyxy = np.array([b.xyxy for _, b in source["physical"]], dtype=np.float32).reshape(-1, 4)
        xyxy *= [width, height, width, height]
        labels = [classNames[b.classId] for _, b in source["physical"]]
        sizes = np.digitize(np.minimum(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1])
                           * 640 / max(width, height), (8, 16, 32))
        if isinstance(deviceId, int):
            torch.cuda.synchronize(deviceId)
        started = perf_counter()
        pred, confidence, views, raw = predictSource(image, source)
        if isinstance(deviceId, int):
            torch.cuda.synchronize(deviceId)
        inferenceMs = (perf_counter() - started) * 1000
        elapsed.append(inferenceMs)
        windowCounts.append(views)
        rawCount += raw
        mergedCount += len(pred)
        overlap = box_iou(torch.from_numpy(xyxy), pred).numpy()
        pcls, gcls = np.zeros(len(pred), dtype=int), np.zeros(len(xyxy), dtype=int)
        matchMatrix = np.zeros((len(pred), len(apIous)), dtype=bool)
        matchesAt50 = {}
        for j, iou in enumerate(apIous):
            matched = taxonomyMatches(overlap, pcls, gcls, iou, classAware=False)
            matchMatrix[list(matched), j] = True
            if j == 0:
                matchesAt50 = matched
        conf = confidence.numpy()
        samples.append((matchMatrix, conf, pcls, gcls))
        frame = {"image": source["image"].name, "cutoffs": {}, "inference_ms": inferenceMs, "windows": views}
        if keepPredictions:
            frame["scored"] = [
                {"xyxy": box, "confidence": float(conf[i]), "matched_target": matchesAt50.get(i)}
                for i, box in enumerate(pred.tolist())
            ]
        for c in cutoffs:
            key = str(c)
            indices = np.flatnonzero(conf >= c)
            active = overlap[:, indices]
            matches = taxonomyMatches(active, pcls[indices], gcls, 0.50, classAware=False)
            found = set(matches.values())
            result = Counter(tp=len(found), fp=len(indices) - len(found), fn=len(gcls) - len(found))
            byCutoff[key].update(result)
            for i, (label, size) in enumerate(zip(labels, sizes)):
                for name in (label, sizeLabels[size]):
                    bySlice[key][name].update(total=1, matched=int(i in found))
            frame["cutoffs"][key] = dict(result)
            if c == 0.25:
                confusion.matrix[0, 0] += result["tp"]
                confusion.matrix[0, 1] += result["fp"]
                confusion.matrix[1, 0] += result["fn"]
                frame["targets"] = [{"class": 0, "xyxy": box.tolist()} for box in xyxy]
                frame["predictions"] = [{"class": 0, "xyxy": pred[i].tolist(), "score": float(conf[i])}
                                        for i in indices.tolist()]
        frames.append(frame)
    _, _, precision, recall, _, ap, *_ = ap_per_class(
        *(np.concatenate(values) for values in zip(*samples)), names={0: binaryNames[0]}, plot=details, save_dir=destination,
    )
    if details:
        confusion.plot(normalize=False, save_dir=destination)
        confusion.plot(normalize=True, save_dir=destination)
    summary = {
        "mode": mode, "weights_sha256": sha256File(weights), "targets": sum(len(row["physical"]) for row in validation),
        "overall": {"map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
                    "precision": float(precision.mean()), "recall": float(recall.mean())},
        "thresholds": {key: {**metrics(counts), "fp_per_image": counts["fp"] / len(validation)}
                       for key, counts in byCutoff.items()},
        "by_slice": bySlice, "frames": frames,
        "timing_ms": {"mean": float(np.mean(elapsed)), "median": float(np.median(elapsed)),
                      "p95": float(np.percentile(elapsed, 95))},
        "windows": {"total": sum(windowCounts), "mean_per_photo": sum(windowCounts) / len(validation),
                    "before_global_nms": rawCount, "after_merge_and_cap": mergedCount},
    }
    saveJson(destination / "evaluation.json", summary)
    return summary


# Build confidence-ranked precision and recall, grouping detections scored at the same threshold.
def curve(evaluation):
    detections = [point for frame in evaluation["frames"] for point in frame["scored"]]
    detections.sort(key=lambda point: -point["confidence"])
    correct = 0
    points = []
    for index, point in enumerate(detections):
        correct += point["matched_target"] is not None
        if index + 1 == len(detections) or detections[index + 1]["confidence"] != point["confidence"]:
            points.append({"confidence": point["confidence"], "tp": correct, "fp": index + 1 - correct,
                           "precision": correct / (index + 1), "recall": correct / evaluation["targets"]})
    return points


# Measure how much input resolution the inference windows can provide for the approved boxes.
def auditProjectedSizes(validation):
    changes = []
    for source in validation:
        with Image.open(source["image"]) as photo:
            width, height = photo.size
        views = inferenceViews(width, height, True)
        for _, box in source["physical"]:
            rect = np.asarray(box.xyxy) * [width, height, width, height]
            shortSide = min(rect[2] - rect[0], rect[3] - rect[1])
            shortestView = min(max(x2 - x1, y2 - y1) for x1, y1, x2, y2 in views
                               if fullyInside((x1, y1, x2, y2), [rect]))
            changes.append({"class": classes[box.classId], "full_px": float(shortSide * 640 / max(width, height)),
                            "best_containing_view_px": float(shortSide * 640 / shortestView)})
    return changes


# Report the primary controls and the crossed inference ablation without using test images.
def compareBinary(sources, b1, b2, device, fullManifest, tileManifest):
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / ".ultralytics"))
    results = {}
    for mode, weights, tiled, main in (("b1-full", b1, False, True), ("b2-tiled", b2, True, True),
                                        ("b1-tiled", b1, True, False), ("b2-full", b2, False, False)):
        print(f"Scoring {mode} on 30 approved full photographs.", flush=True)
        results[mode] = evaluateBinary(weights, sources["val"], device, mode, tiled, main)
    drawTaxonomyExamples(fullData / "data.yaml", results["b1-full"], results["b2-tiled"], binaryNames,
                         output / "validation-examples.jpg",
                         titles=("Original ground truth", "B1 full-frame predictions", "B2 stitched tile predictions"))
    projected = auditProjectedSizes(sources["val"])
    saveJson(output / "comparison.json", {"results": results, "source_validation_boxes": 91, "projected_sizes": projected,
                                          "full_manifest_sha256": sha256File(fullData / "manifest.json"),
                                          "tile_manifest_sha256": sha256File(tileData / "manifest.json"),
                                          "cutoffs": list(cutoffs), "nms_iou": 0.70})
    writeBinaryReport(fullManifest, tileManifest, results, projected)


# Summarize validation accuracy, costs, seam rules, and recall of small tear and chip boxes.
def writeBinaryReport(fullManifest, tileManifest, results, projected):
    kinds = tileManifest["types"]
    skipped = fullManifest["images"]["train"] - tileManifest["source_train_photos"]
    small = [item for item in projected if item["full_px"] < 16]
    recovered = sum(item["best_containing_view_px"] >= 16 for item in small)
    lines = [
        "# Physical-damage localization at 640 px", "",
        "Both YOLOv8n runs started from the same pretrained weights and used seed 42, batch 8, and 50 epochs. "
        "The final-epoch checkpoint is scored for both models. B2's training-time validation used full frames, "
        "so choosing the final epoch avoids selecting B2's checkpoint by a different inference pipeline.", "",
        f"B1 used {fullManifest['images']['train']} full images. B2 used {tileManifest['images']['train']} training views from "
        f"{tileManifest['source_train_photos']} source photos, covering the same {fullManifest['boxes']['train']} known physical boxes "
        f"with {tileManifest['training_box_exposures']} box instances across crops. "
        f"There were {kinds.get('tile_1024', 0)} 1024 px positive tiles, {kinds.get('tile_2048', 0)} larger positive tiles, "
        f"{kinds.get('full_context', 0)} full-image positive views and {kinds.get('verified_background', 0)} verified clean background views.", "",
        f"B2 omitted {skipped} annotation-only photos from crop sampling because they lacked physical boxes "
        "and their source label files were not empty. B1 used the complete 136-photo split as requested.", "",
        "The regular grid uses a 75% stride and anchors the final windows to the source edges. Larger windows and full-image "
        "context handle long or boundary-spanning defects. A training tile is rejected if it cuts through any known physical "
        "box. Every retained box is checked by mapping it back to its original coordinates. Unlabeled crops from "
        "positive photos are excluded. Reader-added annotations were removed from the positive taxonomy.", "",
        "The 30 validation photos and 91 physical boxes stay in original coordinates. B2 uses 1024 px and 2048 px windows "
        "plus one full-image context pass, then translates detections back and runs global IoU 0.70 NMS. "
        "Both inference modes use confidence 0.001 for AP, one-to-one IoU thresholds 0.50 through 0.95, and a 300-detection "
        "limit per source file. The held-out test set was unused.", "",
        f"On the full frame, {len(small)} validation boxes had a short side below 16 input pixels. "
        f"For {recovered} of those, a fully containing tile raised the short side to at least 16 pixels. "
        "This is geometric detail available to the detector. The recall slices below show whether it was used.", "",
        "| Mode | mAP@50 | mAP@50-95 | Precision | Recall | Windows per photo | Mean ms / photo | p95 ms / photo |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results.items():
        values = " | ".join(percent(result["overall"][key]) for key in ("map50", "map50_95", "precision", "recall"))
        time = result["timing_ms"]
        lines.append(f"| {name} | {values} | {result['windows']['mean_per_photo']:.1f} | {time['mean']:.1f} | {time['p95']:.1f} |")
    lines.extend(["", "AP-table precision and recall are at the best F1 point. Timing excludes source-file decode and plotting. "
                  "It includes cropping, prediction, and global NMS after warm-up, with up to eight windows per GPU batch.",
                  "", "| Mode | Confidence | Correct | Missed | FP per photo | Precision | Recall | Chips | Tears | Short side <16 px |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, result in results.items():
        if name not in ("b1-full", "b2-tiled"):
            continue
        for c, counts in result["thresholds"].items():
            slices = result["by_slice"][c]
            small = [slices[size] for size in sizeLabels[:2]]
            chip, tear = slices["chip"], slices["tear"]
            lines.append(f"| {name} | {c} | {counts['tp']} | {counts['fn']} | {counts['fp_per_image']:.2f} | "
                         f"{percent(counts['precision'])} | {percent(counts['recall'])} | "
                         f"{chip['matched']} / {chip['total']} | {tear['matched']} / {tear['total']} | "
                         f"{sum(s['matched'] for s in small)} / {sum(s['total'] for s in small)} |")
    b1 = results["b1-full"]["thresholds"]["0.25"]
    b2 = results["b2-tiled"]["thresholds"]["0.25"]
    b1Tiles = results["b1-tiled"]["thresholds"]["0.25"]
    b2Full = results["b2-full"]["thresholds"]["0.25"]
    lines.extend(["", "## What changed", "",
                  f"At confidence 0.25, B1 full-frame detected {b1['tp']} boxes and B2 tiled detected {b2['tp']}. "
                  f"Using tiled inference with B1's weights detected {b1Tiles['tp']}. Using full-frame inference with B2's weights "
                  f"detected {b2Full['tp']}. The crossed inference pass separates the contribution of inference views from the trained weights.",
                  "", "The comparisons use one seed and 30 photos. Tile sampling changes both the number of batches per epoch and "
                  "the scale distribution of known defects. Large context views mean B2 is a tiled-plus-context pipeline. "
                  "The small-defect bin uses the projected short side at 640 px on the original frame.", "",
                  "[Side-by-side examples at 0.25](validation-examples.jpg) | [Raw results and diagnostic slices](comparison.json) | "
                  "[B1 confusion matrix](b1-full/confusion_matrix.png) | [B2 confusion matrix](b2-tiled/confusion_matrix.png)", "",
                  "[B1 training curves](../../../models/baseline/physical-b1-640/baseline/results.png) | "
                  "[B2 training curves](../../../models/baseline/physical-b2-640/baseline/results.png) | "
                  "[B1 scored checkpoint](../../../models/baseline/physical-b1-640/baseline/weights/last.pt) | "
                  "[B2 scored checkpoint](../../../models/baseline/physical-b2-640/baseline/weights/last.pt)", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


# Prepare or train the selected physical-damage experiment.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        sources, sourceHash = sourcePhotos()
        manifest = prepareFull(sources, sourceHash)
        if args.prepare_only:
            prepareTiles(sources, sourceHash)
        elif args.b1_only:
            trainBinary(fullData, fullRun, manifest)
        else:
            tiles = prepareTiles(sources, sourceHash)
            b1, device = trainBinary(fullData, fullRun, manifest)
            b2, _ = trainBinary(tileData, tileRun, tiles)
            compareBinary(sources, b1, b2, device, manifest, tiles)
            sourcePhotos()
            verifyStage(fullData, sourceHash)
            verifyStage(tileData, sourceHash)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
