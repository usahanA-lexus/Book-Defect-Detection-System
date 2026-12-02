"""Run comic damage learning diagnostics and controlled comic fine-tuning."""

# Functions in this file
# - prepareMix(), scoringInputs(), sourceRows(), auditTiles(), prepareSanity(), train(), loadRouteImage(), scoreRoutes(), checkSanity()
# - importedCloseups(), cropWindows(), prepareControlled(), groupScores()
# - chooseOperatingPoint(), drawTargetExamples(), compare(), writeReport(), main()

import argparse
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from src.annotation_review import loadJson, requireJsonObject, saveJson
from src.book_region import openPhoto
from src.comic_inspection import (comicImage, defaultCollection, defaultConfidence, defaultWeights, demoConfidence,
                                  demoWeights, demoWeightsHash, inspectionPlan, inspectionRegion, loadFeedback,
                                  originalPixels, pilotData as pilot)
from src.compare_curated import drawTaxonomyExamples
from src.curate_dataset import fingerprint
from src.dataset_format import DatasetError, sha256File
from src.dataset_inspection import parseBox
from src.physical_damage import (binaryNames, curve, detectSource, evaluateBinary, fullyInside, inferenceViews, reports,
                                tileData, tileLabel, tileRun, trainingViews)
from src.preprocess import writeDataYaml
from src.review_geometry import boxOverlap
from src.train import pickDevice, trainingData


names: dict[int, str] = dict(enumerate(binaryNames))
cutoffs = (0.001, 0.01, 0.03, 0.05, 0.10, 0.25, demoConfidence, defaultConfidence)
mixed = tileData.parent / "comic_pilot_mix_v1"
pilotRun = tileRun.parent / "comic-pilot-v1"
dataRoot = mixed.parent / "comic_controlled_v1"
modelRoot = tileRun.parent / "comic-controlled-v1"
reportRoot = reports / "comic-controlled-v1"


# Preserve all B2 training views and append only the three comics assigned to training.
def prepareMix():
    comic = loadJson(pilot / "manifest.json")
    base = loadJson(tileData / "manifest.json")
    if comic is None or base is None:
        raise DatasetError("The frozen comic-pilot and B2 dataset manifests are required.")
    if set(comic["training_issues"]) & set(comic["validation_issues"]):
        raise DatasetError("A physical comic appears in more than one split.")
    summary = {"source_comic_sha256": sha256File(pilot / "manifest.json"),
               "source_b2_sha256": sha256File(tileData / "manifest.json"),
               "images": {"train": 207, "val": 30}}
    if mixed.exists():
        saved = loadJson(mixed / "mix.json")
        if saved is None or any(saved.get(k) != v for k, v in summary.items()):
            raise DatasetError("The existing mixed dataset references different source versions.")
        for relative, digest in saved["files"].items():
            if sha256File(mixed / relative) != digest:
                raise DatasetError(f"The mixed dataset file changed: {relative}")
        return comic
    records = [(tileData, name, digest) for name, digest in base["files"].items()
               if name.startswith(("images/train/", "labels/train/"))]
    for row in comic["files"]:
        split = row["split"]
        if split not in ("train", "val") or row["issue"] not in comic["training_issues" if split == "train" else "validation_issues"]:
            raise DatasetError("Comic manifest contains an invalid split assignment.")
        records.extend((pilot, row[key], row[key + "_sha256"]) for key in ("image", "label"))
    with TemporaryDirectory(dir=mixed.parent, prefix=".comic-mix-") as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        hashes = {}
        for origin, relative, digest in records:
            path = (origin / relative).resolve()
            target = stage / relative
            if not path.is_relative_to(origin) or not target.resolve().is_relative_to(stage):
                raise DatasetError("Unexpected file path in the source manifest.")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or sha256File(path) != digest:
                raise DatasetError(f"Source changed or output name already exists: {relative}")
            shutil.copyfile(path, target)
            if sha256File(target) != digest:
                raise DatasetError(f"Copied file changed: {relative}")
            hashes[relative] = digest
        trainHashes = {d for name, d in hashes.items() if name.startswith("images/train/")}
        valHashes = {d for name, d in hashes.items() if name.startswith("images/val/")}
        if trainHashes & valHashes:
            raise DatasetError("Identical images cross training and validation.")
        writeDataYaml(stage / "data.yaml", list(binaryNames), ("train", "val"))
        hashes["data.yaml"] = sha256File(stage / "data.yaml")
        dataset, images = trainingData(stage / "data.yaml")
        if dataset.splits["test"] or {s: len(files) for s, files in images.items()} != summary["images"]:
            raise DatasetError("The final mix must have 207 training views and 30 validation photographs.")
        saveJson(stage / "mix.json", summary | {"files": hashes})
        stage.rename(mixed)
    print(f"Prepared the frozen comic training mix at {mixed}.", flush=True)
    return comic


# Parse every stored label and retain the exact source file used for scoring.
def sourceRows(manifest, split, positiveOnly=False):
    sources = []
    for row in manifest["files"]:
        if row["split"] != split or (positiveOnly and not row["boxes"]):
            continue
        image, label = (pilot / row[key] for key in ("image", "label"))
        if sha256File(image) != row["image_sha256"] or sha256File(label) != row["label_sha256"]:
            raise DatasetError(f"Frozen comic file changed: {image.name}")
        boxes = [(line, parseBox(line, names)) for line in label.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if len(boxes) != row["boxes"]:
            raise DatasetError(f"Unexpected annotation count on {image.name}.")
        sources.append(row | {"image": image, "label": label, "physical": boxes})
    return sources


# Verify round trips for every fully contained box and account for window-boundary cases.
def auditTiles(sources):
    records = []
    for row in sources:
        image = openPhoto(row["image"])
        h, w = image.shape[:2]
        boxes = np.array([box.xyxy for _, box in row["physical"]]) * [w, h, w, h]
        full = (0, 0, w, h)
        windows = inferenceViews(w, h, True)
        chosen = trainingViews(w, h, boxes, False)
        if set.union(*(idx for _, idx, _ in chosen)) != set(range(len(boxes))):
            raise DatasetError("A selected training crop lost a damage box.")
        coverage = [0] * len(boxes)
        clipped = 0
        min640 = []
        for x1, y1, x2, y2 in windows:
            crop = image[y1:y2, x1:x2]
            if crop.shape[:2] != (y2 - y1, x2 - x1):
                raise DatasetError("A tile's pixel dimensions differ from its coordinates.")
            window = (x1, y1, x2, y2)
            for i, box in enumerate(boxes):
                inside = fullyInside(window, [box])
                clipped += inside is None
                if inside:
                    tileLabel(box, window)
                    coverage[i] += int(window != full)
        for box in boxes:
            min640.append(float(min(box[2] - box[0], box[3] - box[1]) * 640 / max(w, h)))
        records.append({"image": row["image"].name, "size": [w, h], "boxes": len(boxes),
                        "min_side_at_640": min640, "non_full_window_coverage": coverage,
                        "partially_visible_box_windows": clipped, "positive_crop_count": len(chosen)})
    return records


# Stage identical train and validation pixels solely for the memorization diagnostic.
def prepareSanity(manifest):
    sources = sourceRows(manifest, "train", positiveOnly=True)
    if len(sources) != 10 or sum(len(row["physical"]) for row in sources) != 22:
        raise DatasetError("The diagnostic expects the frozen 10 photos and 22 boxes.")
    root = dataRoot / "sanity"
    reportRoot.mkdir(parents=True, exist_ok=True)
    saveJson(reportRoot / "coordinate-audit.json", auditTiles(sources))
    for split in ("train", "val"):
        for row in sources:
            for key, folder in (("image", "images"), ("label", "labels")):
                target = root / folder / split / row[key].name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(row[key], target)
                if sha256File(target) != sha256File(row[key]):
                    raise DatasetError(f"Diagnostic input already exists with different content: {target}")
    yaml = root / "data.yaml"
    writeDataYaml(yaml, list(binaryNames), ("train", "val"))
    trainingData(yaml)
    return yaml, sources


# Train an isolated checkpoint and keep timing, settings and source-checkpoint provenance.
def train(mode, yaml, weights, epochs, **settings):
    run = modelRoot / mode
    done = loadJson(run / "run.json")
    device = pickDevice("0")
    params = dict(imgsz=640, epochs=epochs, seed=42, workers=0,
                  amp=False, deterministic=True, optimizer="AdamW", lr0=0.001,
                  patience=0, batch=8, degrees=0.0, translate=0.0, scale=0.0,
                  hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0, flipud=0.0,
                  mosaic=0.0, mixup=0.0, warmup_epochs=0.0)
    params.update(settings)
    params["device"] = device
    expected = {"settings": params, "initial_weights_sha256": sha256File(weights),
                "data_yaml_sha256": sha256File(yaml)}
    if done is not None:
        if any(done[key] != value for key, value in expected.items()):
            raise DatasetError(f"Existing run {mode} has different settings.")
        return run
    if run.exists():
        raise DatasetError(f"An unfinished run already exists at {run}.")
    modelRoot.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(modelRoot / ".ultralytics"))
    import torch
    from ultralytics import YOLO

    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    YOLO(str(weights)).train(data=str(yaml), project=str(modelRoot), name=mode, exist_ok=False, plots=True, **params)
    for filename in ("weights/best.pt", "weights/last.pt", "results.csv", "train_batch0.jpg"):
        if not (run / filename).is_file():
            raise DatasetError(f"YOLO did not produce {filename} for {mode}.")
    saveJson(run / "run.json", expected | {
        "elapsed_seconds": perf_counter() - started,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    })
    return run


# Decode the untouched original the same way that the comic app does.
def loadRouteImage(source):
    return originalPixels(source["original"]) if "original" in source else openPhoto(source["image"])


# Verify photo identity and resolve outlines once for every route in a comparison.
def scoringInputs(sources, *, useOriginal=False):
    photos = []
    geometry = {}
    for row in sources:
        folder = defaultCollection / row["issue"] / row["photo"]
        photo = loadJson(folder / "photo.json")
        path = row["image"]
        if photo is None or photo["sha256"] != row["source_sha256"]:
            raise DatasetError(f"The saved comic photo metadata does not match {path.name}.")
        source = row
        if useOriginal:
            original = folder / photo["original"]
            if sha256File(original) != row["source_sha256"]:
                raise DatasetError(f"The original comic photo changed: {path.name}")
            source = row | {"original": original}
        image = loadRouteImage(source)
        if image.shape[:2] != (photo["height"], photo["width"]):
            raise DatasetError(f"The saved comic photo dimensions do not match {path.name}.")
        mode, region = inspectionRegion(image, photo["view"], photo.get("corners"), True)
        printed = [tag["xyxy"] for tag in loadFeedback(folder)["boxes"].values()
                   if tag["decision"] == "print" and tag["photo_sha256"] == row["source_sha256"]]
        geometry[path.name] = {"issue": row["issue"], "view": photo["view"], "mode": mode,
                               "region": region, "printed": printed}
        photos.append(source)
    return photos, geometry


# Compare direct full-frame YOLO, the current app, and an optional tile fallback on identical labels.
def scoreRoutes(checkpoint, sources, geometry, destination, routes, *, details=True):
    results = {}
    for route in routes:
        def predict(model, image, device, source, route=route):
            entry = geometry[source["image"].name]
            _, region, tiled = inspectionPlan(entry["mode"], entry["region"], route)
            return detectSource(model, image, tiled, device, region=region)

        results[route] = evaluateBinary(checkpoint, sources, "0", route, route != "direct", details, predict=predict,
                                        cutoffs=cutoffs, outputRoot=destination, keepPredictions=True,
                                        classNames=binaryNames, loadImage=loadRouteImage)
    return results


# Require the scratch detector to recover a majority of the exact training targets before continuing.
def checkSanity(run, sources, destination):
    sources, geometry = scoringInputs(sources)
    results = scoreRoutes(run / "weights/best.pt", sources, geometry, destination / "sanity", ("direct", "app"))
    direct, app = [result["thresholds"]["0.05"]["tp"] for result in results.values()]
    passed = direct >= 16 and app >= 16
    saveJson(destination / "sanity.json", {"passed": passed, "cutoff": 0.05, "minimum_correct": 16,
             "train_photos": 10, "targets": 22, "results": {
                 name: {k: row[k] for k in ("overall", "thresholds", "timing_ms")} for name, row in results.items()}})
    print(f"Sanity diagnostic at confidence 0.05: direct {direct}/22, app {app}/22.", flush=True)
    return passed


# Import handwritten boxes or an explicit whole-photo clean confirmation.
def importedCloseups(manifest):
    heldOut = set(manifest["validation_issues"])
    protected = {row["source_sha256"] for row in manifest["files"]}
    holdoutHashes = [fingerprint(pilot / row["image"])[0] for row in manifest["files"] if row["split"] == "val"]

    def identity(issue):
        return tuple("".join(c for c in issue.get(key, "").casefold() if c.isalnum())
                     for key in ("title", "issue_number"))

    holdoutKeys = {identity(requireJsonObject(defaultCollection / issue / "issue.json")) for issue in heldOut}
    for path in sorted(defaultCollection.glob("*/*/photo.json")):
        photo = requireJsonObject(path)
        folder = path.parent
        issue = folder.parent.name
        if photo.get("purpose") != "damage_closeup" or issue in heldOut or photo["sha256"] in protected:
            continue
        issueRecord = requireJsonObject(folder.parent / "issue.json")
        key = identity(issueRecord)
        sameBook = any(key[1] == other[1] and SequenceMatcher(None, key[0], other[0]).ratio() >= 0.85
                       for other in holdoutKeys)
        if issue not in manifest["training_issues"] and (not all(key) or sameBook):
            continue
        ledger = loadFeedback(folder)
        manual = list(ledger["manual"].values())
        boxes = [entry["xyxy"] for entry in manual
                 if entry["decision"] == "damage" and entry["photo_sha256"] == photo["sha256"]]
        decisions = [entry["decision"] for entry in (*manual, *ledger["boxes"].values())]
        cleanRecord = ledger["clean"]
        clean = (cleanRecord is not None and cleanRecord["photo_sha256"] == photo["sha256"]
                 and "damage" not in decisions and "uncertain" not in decisions)
        if (not boxes and not clean) or "uncertain" in decisions:
            continue
        original = folder / photo["original"]
        data = original.read_bytes()
        if sha256(data).hexdigest() != photo["sha256"]:
            raise DatasetError(f"Imported source image changed: {original}")
        imageHash = fingerprint(original)[0][0]
        if any((imageHash ^ rotation).bit_count() <= 7 for signatures in holdoutHashes for rotation in signatures):
            continue
        image, _ = comicImage(BytesIO(data))
        if image.size != (photo["width"], photo["height"]):
            raise DatasetError(f"Imported source dimensions changed: {original}")
        region = (0, 0, image.width, image.height)
        pixels = np.array(boxes).reshape(-1, 4)
        if boxes:
            x1, y1 = pixels[:, :2].min(axis=0)
            x2, y2 = pixels[:, 2:].max(axis=0)
            padx, pady = max(8, (x2 - x1) // 5), max(8, (y2 - y1) // 5)
            region = (max(0, x1 - padx), max(0, y1 - pady), min(image.width, x2 + padx), min(image.height, y2 + pady))
            if min(region[2] - region[0], region[3] - region[1]) < 32:
                continue
            image = image.crop(region)
            pixels = pixels - [region[0], region[1], region[0], region[1]]
        protected.add(photo["sha256"])
        yield {"name": photo["id"], "issue": issue, "image": cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR),
               "pixel_boxes": pixels, "source_hash": photo["sha256"], "source_window": list(map(int, region)), "clean": clean}


# Choose four positive windows using the same native sizes and positions as inference.
def cropWindows(width, height, boxes):
    full = (0, 0, width, height)
    options = []
    for window in inferenceViews(width, height, True):
        if window != full:
            inside = fullyInside(window, boxes)
            if inside:
                options.append((window, inside))
    coverage = Counter()
    chosen = [(full, set(range(len(boxes))))]
    for _ in range(4):
        if not options:
            chosen.append(chosen[0])
            continue
        unique = [option for option in options if option not in chosen]
        entry = max(unique or options, key=lambda item: (
            sum(1 / (1 + coverage[i]) for i in item[1]),
            -(item[0][2] - item[0][0]) * (item[0][3] - item[0][1]),
        ))
        chosen.append(entry)
        coverage.update(entry[1])
    return chosen


# Freeze both training recipes together so subsequent uploads cannot change their comparison.
def prepareControlled(manifest, suffix=""):
    destination = dataRoot / ("controlled" + suffix)
    frozen = loadJson(destination / "manifest.json")
    sourceDigest = sha256File(mixed / "mix.json")
    if frozen is not None:
        if frozen["source_mix_sha256"] != sourceDigest:
            raise DatasetError("The frozen baseline training mix changed.")
        for name, digest in frozen["files"].items():
            if sha256File(destination / name) != digest:
                raise DatasetError(f"Controlled dataset file changed: {name}")
        return destination
    if destination.exists():
        raise DatasetError(f"Incomplete controlled dataset at {destination}.")
    positives = sourceRows(manifest, "train", positiveOnly=True)
    hashList = requireJsonObject(mixed / "mix.json")["files"]
    skip = {name for row in positives for name in (f"images/train/{row['image'].name}", f"labels/train/{row['label'].name}")}
    added = list(importedCloseups(manifest))
    cleanCount = sum(item["clean"] for item in added)
    positiveCount = len(added) - cleanCount
    records = []
    cleanViews = []
    files = {}
    print(f"Freezing the controlled recipes with {positiveCount} new damage photos and {cleanCount} confirmed clean photos.",
          flush=True)
    with TemporaryDirectory(dir=dataRoot, prefix=".comic-control-") as temporary:
        stage = Path(temporary) / "recipes"
        stage.mkdir()
        for recipe in ("c2", "c3"):
            root = stage / recipe
            for name, digest in hashList.items():
                if name == "data.yaml" or name in skip:
                    continue
                src, target = mixed / name, root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                if sha256File(target) != digest:
                    raise DatasetError(f"Shared validation or training input changed: {name}")
            pending = []
            for row in positives:
                image = openPhoto(row["image"])
                height, width = image.shape[:2]
                pixels = np.array([label.xyxy for _, label in row["physical"]]) * [width, height, width, height]
                pending.append({"image": image, "name": row["image"].stem, "issue": row["issue"],
                                "pixel_boxes": pixels, "source_hash": row["source_sha256"], "original": row})
            for item in [*pending, *added]:
                image, boxes = item["image"], item["pixel_boxes"]
                h, w = image.shape[:2]
                full = (0, 0, w, h)
                clean = item.get("clean", False)
                if clean:
                    copies = [(full, set())]
                elif recipe == "c2":
                    copies = [(full, set(range(len(boxes))))] * 5
                else:
                    copies = cropWindows(w, h, boxes)
                for index, (window, selected) in enumerate(copies):
                    stem = f"comic_{item['name']}_{index}"
                    photo = root / "images/train" / (stem + ".jpg")
                    label = root / "labels/train" / (stem + ".txt")
                    original = item.get("original")
                    if original and window == full:
                        shutil.copyfile(original["image"], photo)
                        shutil.copyfile(original["label"], label)
                    else:
                        x, y, right, bottom = window
                        success, encoded = cv2.imencode(".jpg", image[y:bottom, x:right], [cv2.IMWRITE_JPEG_QUALITY, 96])
                        if not success:
                            raise DatasetError(f"Could not encode {photo.name}.")
                        photo.write_bytes(encoded.tobytes())
                        label.write_text("".join(tileLabel(boxes[i], window) + "\n" for i in sorted(selected)), encoding="utf-8")
                    views = cleanViews if clean else records
                    views.append({"recipe": recipe, "file": photo.name, "issue": item["issue"], "source": item["source_hash"],
                                  "window": window, "source_window": item.get("source_window"), "boxes": len(selected)})
            yaml = root / "data.yaml"
            writeDataYaml(yaml, list(binaryNames), ("train", "val"))
            _, splits = trainingData(yaml)
            if {name: len(paths) for name, paths in splits.items()} != {"train": 247 + 5 * positiveCount + cleanCount, "val": 30}:
                raise DatasetError(f"Unexpected number of {recipe} images.")
            for sub in ("images", "labels"):
                for path in (root / sub).rglob("*.*"):
                    files[path.relative_to(stage).as_posix()] = sha256File(path)
            files[yaml.relative_to(stage).as_posix()] = sha256File(yaml)
        saveJson(stage / "manifest.json", {"source_mix_sha256": sourceDigest, "imported_photos": positiveCount,
                                          "imported_clean_photos": cleanCount, "positive_views": records,
                                          "clean_views": cleanViews, "files": files})
        stage.rename(destination)
    return destination


# Report photo types separately without attributing target categories absent from the labels.
def groupScores(result, geometry, cutoff):
    groups = {}
    key = str(cutoff)
    for frame in result["frames"]:
        view = geometry[frame["image"]]["view"]
        group = "spine/corner" if view in ("spine", "corners") else "cover/page"
        totals = groups.setdefault(group, Counter())
        totals.update(frame["cutoffs"][key])
        totals["photos"] += 1
        totals["milliseconds"] += frame["inference_ms"]
        totals["windows"] += frame["windows"]
        totals["confirmed_print_fp"] += sum(
            candidate["confidence"] >= cutoff and candidate["matched_target"] is None
            and any(boxOverlap(candidate["xyxy"], box) >= 0.5 for box in geometry[frame["image"]].get("printed", []))
            for candidate in frame["scored"]
        )
        totals["clean_photo_fp"] += frame["cutoffs"][key]["fp"] if not frame["targets"] else 0
    return {group: dict(row) | {"mean_ms": row["milliseconds"] / row["photos"],
                                "mean_windows": row["windows"] / row["photos"]} for group, row in groups.items()}


# Favor correct detections under a predeclared false-alarm budget of one per image.
def chooseOperatingPoint(results, photos):
    candidates = []
    for model, routes in results.items():
        for route, result in routes.items():
            points = curve(result)
            for i, point in enumerate(points):
                if 0 < point["tp"] and (photos is None or point["fp"] <= photos):
                    lower = points[i + 1]["confidence"] if i + 1 < len(points) else 0.001
                    candidates.append({"model": model, "route": route, **point,
                                       "confidence": (point["confidence"] + lower) / 2,
                                       "map50": result["overall"]["map50"]})
    if not candidates:
        return None
    if photos is None:
        return max(candidates, key=lambda p: (2 * p["precision"] * p["recall"] / (p["precision"] + p["recall"]),
                                              p["tp"], -p["fp"], p["map50"]))
    return max(candidates, key=lambda candidate: (candidate["tp"], -candidate["fp"], candidate["map50"],
                                                   candidate["route"] == "app", candidate["model"] == "b2"))


# Show each ground-truth defect up close with any independently matched model prediction.
def drawTargetExamples(sources, before, after, cutoff, title, destination, *, baselineLabel="Original B2"):
    from PIL import Image, ImageDraw, ImageFont

    frames = [{frame["image"]: frame for frame in result["frames"]} for result in (before, after)]
    width, height = 312, 170
    canvas = Image.new("RGB", (3 * width, 42 + height * before["targets"]), "#f5e8ef")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for column, caption in enumerate(("Labeled defect", baselineLabel + " candidate", title + " candidate")):
        draw.text((column * width + 10, 11), caption, fill="#462738", font=font)
    index = 0
    for source in sources:
        filename = source["image"].name
        targets = frames[0][filename]["targets"]
        if not targets:
            continue
        with Image.open(source["image"]) as photo:
            for boxIndex, target in enumerate(targets):
                a, b, c, d = target["xyxy"]
                margin = max(24, 0.45 * max(c - a, d - b))
                region = (int(max(0, a - margin)), int(max(0, b - margin)),
                          int(min(photo.width, c + margin + 1)), int(min(photo.height, d + margin + 1)))
                crop = photo.crop(region).convert("RGB")
                crop.thumbnail((width - 20, height - 38))
                sx, sy = crop.width / (region[2] - region[0]), crop.height / (region[3] - region[1])
                matches = [next((p for p in result[filename]["scored"] if p["matched_target"] == boxIndex), None)
                           for result in frames]
                for column, candidate in enumerate([target, *matches]):
                    x, y = column * width + 10, 42 + index * height
                    canvas.paste(crop, (x, y))
                    label = f"Defect {index + 1}"
                    if candidate is not None:
                        left, top, right, bottom = candidate["xyxy"]
                        draw.rectangle((x + max(0, (left - region[0]) * sx), y + max(0, (top - region[1]) * sy),
                                        x + min(crop.width, (right - region[0]) * sx),
                                        y + min(crop.height, (bottom - region[1]) * sy)),
                                       outline="#3affa6" if column == 0 else "#ff65ba", width=2)
                    if column:
                        label = "No match at IoU 0.50"
                        if candidate is not None:
                            score = candidate["confidence"]
                            label = f"{score:.4f}" + (" (below example cutoff)" if score < cutoff else "")
                    draw.text((x, y + crop.height + 3), label, fill="#462738", font=font)
                index += 1
    canvas.save(destination, quality=95)


# Score every model on the frozen held-out comic photos and save the evidence behind any deployment choice.
def compare(manifest, controlled, checkpoints, destination):
    validation, geometry = scoringInputs(sourceRows(manifest, "val"), useOriginal=True)
    if len(validation) != 30 or sum(len(row["physical"]) for row in validation) != 8:
        raise DatasetError("Expected 30 held-out photos with eight labeled defects.")
    results = {
        name: scoreRoutes(weights, validation, geometry, destination / name, ("app", "full-frame", "tile-fallback"))
        for name, weights in checkpoints.items()
    }
    positives = sourceRows(manifest, "train", positiveOnly=True)
    directGeometry = {row["image"].name: {"mode": "Full-frame fallback", "region": None} for row in positives}
    trainRecall = {}
    for name, weights in checkpoints.items():
        diagnostic = scoreRoutes(weights, positives, directGeometry, destination / name / "training-photos",
                                 ("direct",), details=False)["direct"]
        trainRecall[name] = diagnostic["thresholds"]
    choice = chooseOperatingPoint(results, len(validation))
    baselines = {"b2", "pilot", "demo"}
    candidate = chooseOperatingPoint({k: v for k, v in results.items() if k not in baselines}, None)
    examplePoint = choice if choice and choice["model"] not in baselines else candidate
    compareName = (examplePoint["model"] if examplePoint else
                   max((name for name in results if name not in baselines),
                       key=lambda name: results[name]["full-frame"]["overall"]["map50"]))
    baselineName = "demo" if "demo" in results else "b2"
    baselineLabel = "Current C2 demo" if baselineName == "demo" else "Original B2"
    route = "full-frame" if baselineName == "demo" else (examplePoint["route"] if examplePoint else "app")
    cutoff = demoConfidence if baselineName == "demo" else (examplePoint["confidence"] if examplePoint else 0.03)
    before, after = results[baselineName][route], results[compareName][route]
    for result in (before, after):
        for frame in result["frames"]:
            active = [box for box in frame["scored"] if box["confidence"] >= cutoff]
            count = sum(box["matched_target"] is not None for box in active)
            frame["cutoffs"][str(cutoff)] = {"tp": count, "fn": len(frame["targets"]) - count, "fp": len(active) - count}
    drawTaxonomyExamples(mixed / "data.yaml", before, after, binaryNames, destination / "examples.jpg",
                         titles=("Confirmed damage", baselineLabel, compareName.upper()),
                         cutoff=cutoff, showFalseAlarms=True)
    drawTargetExamples(validation, before, after, cutoff, compareName.upper(), destination / "damage-detail.jpg",
                       baselineLabel=baselineLabel)
    summary = {name: {
        routeName: {key: result[key] for key in ("overall", "thresholds", "timing_ms", "windows", "by_slice", "weights_sha256")}
        | {"views": {str(c): groupScores(result, geometry, c) for c in cutoffs},
           "highest_correct_confidence": max((point["confidence"] for point in curve(result) if point["tp"]), default=None)}
        for routeName, result in routes.items()
    } for name, routes in results.items()}
    saveJson(destination / "comparison.json", {"photos": len(validation), "targets": 8, "results": summary,
                                               "training_photo_thresholds": trainRecall, "selection": choice,
                                               "validation_manifest_sha256": sha256File(pilot / "manifest.json"),
                                               "validation_issues": manifest["validation_issues"],
                                               "experimental_candidate": candidate})
    writeReport(controlled, results, summary, trainRecall, choice, candidate, compareName, cutoff, route,
                destination, checkpoints)
    print(f"Validation evidence and deployment decision: {destination / 'report.md'}", flush=True)


# Generate a course-project report with explicit diagnostic, validation, and deployment sections.
def writeReport(controlled, results, summary, trainRecall, choice, candidate, comparison, cutoff, route,
                destination, checkpoints):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    frozen = requireJsonObject(controlled / "manifest.json")
    settings = requireJsonObject(destination / "sanity.json")
    audit = loadJson(reportRoot / "coordinate-audit.json")
    if not isinstance(audit, list):
        raise DatasetError("The saved coordinate audit is missing or invalid.")
    sides = [side for row in audit for side in row["min_side_at_640"]]
    uncovered = sum(value == 0 for row in audit for value in row["non_full_window_coverage"])
    title = {"b2": "Original B2", "pilot": "Prior comic pilot", "demo": "Current C2 demo",
             "c2": "C2" if "demo" not in results else "C2 with new photos",
             "c3": "C3" if "demo" not in results else "C3 with new photos", "fresh": "Fresh YOLOv8n"}
    direct = settings["results"]["direct"]["thresholds"]["0.05"]["tp"]
    app = settings["results"]["app"]["thresholds"]["0.05"]["tp"]
    overview = (f"At 0.05 the isolated diagnostic found {direct}/22 training defects with direct YOLO and "
                f"{app}/22 with the app route. "
                "The comparison below measures transfer to held-out comic issues.")
    if choice:
        overview += (f" {title[choice['model']]} met the false-alarm budget with {choice['tp']}/8 labeled defects "
                     f"and {choice['fp']} false alarms over 30 photos. The result supports a limited demo.")
    lines = ["# Comic physical-damage experiments", "", overview, "", "## Training pipeline diagnostic", "",
             f"All 10 training images and 22 labels loaded. At 640 px the shortest projected defect side ranged "
             f"from {min(sides):.1f} to {max(sides):.1f} px. The audit checked that tile labels round-trip "
             f"to source pixels within 0.0001 px. {uncovered} boxes had no fully containing non-full-frame "
             "inference window, so full-image context remains useful.",
             "", "The temporary B2-initialized detector trained for 100 epochs at 640 px with geometric and "
             "color augmentation disabled. The following rows score the exact training images.",
             "", "| Inference | Confidence | Correct | Missed | False alarms | Recall | mAP@50 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, result in settings["results"].items():
        for c in (0.001, 0.05, 0.25):
            m = result["thresholds"][str(c)]
            lines.append(f"| {mode} | {c:g} | {m['tp']}/22 | {m['fn']} | {m['fp']} | {m['recall']:.1%} "
                         f"| {result['overall']['map50']:.2%} |")
    lines += ["", "Direct inference on those same training photos for the experiment checkpoints.", "",
              "| Model | Correct at 0.05 | Correct at 0.25 |", "|---|---:|---:|"]
    for name, thresholds in trainRecall.items():
        lines.append(f"| {title[name]} | {thresholds['0.05']['tp']}/22 | {thresholds['0.25']['tp']}/22 |")
    lines += ["", "[Actual YOLO training batch 0](../../../models/baseline/comic-controlled-v1/sanity/train_batch0.jpg) · "
              "[Training batch 1](../../../models/baseline/comic-controlled-v1/sanity/train_batch1.jpg) · "
              f"[Coordinate audit]({Path(os.path.relpath(reportRoot / 'coordinate-audit.json', destination)).as_posix()})",
              "", "## Held-out comic validation", "",
              "Both recipes used the same three training issues, 179 original B2 views, 18 verified comic "
              "negatives, 50 positive comic views from the 10 frozen photographs, and "
              f"{frozen['imported_photos']} new damage close-ups repeated five times each, and "
              f"{frozen.get('imported_clean_photos', 0)} newly confirmed clean photos used once per recipe. C2 repeats full photos. "
              "C3 keeps one full view per photo and prioritizes verified positive 1024/2048-px native windows "
              "for the other views. C3 alone applies scale 0.2 and mild HSV jitter. Both used 45 epochs, batch 8, "
              "seed 42, 640-px model input, and no mosaic or mixup. C2 and C3 initialized from original B2. "
              "Checkpoint selection within training used Ultralytics best.pt.",
              "", "All validation runs used the same 30 photos from two held-out issues and eight independently labeled "
              "defects from one issue. Inference decoded the original photo bytes with the app's orientation handling. "
              "TP uses one-to-one matching at IoU 0.50. No final test photos were used.",
              "", "| Model | Inference | mAP@50 | mAP@50–95 | Best correct-match confidence | Median model time |",
              "|---|---|---:|---:|---:|---:|"]
    fig = Figure(figsize=(7.2, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for name, routes in results.items():
        for inference, r in routes.items():
            highest = summary[name][inference]["highest_correct_confidence"]
            highestText = f"{highest:.4f}" if highest is not None else "—"
            lines.append(f"| {title[name]} | {inference} | {r['overall']['map50']:.3%} "
                         f"| {r['overall']['map50_95']:.3%} | {highestText} | {r['timing_ms']['median']:.1f} ms |")
        result = routes["app"]
        points = curve(result)
        ax.step([p["recall"] for p in points], [p["precision"] for p in points], where="post", label=title[name])
    ax.set(xlabel="Recall on eight labeled comic defects", ylabel="Precision", xlim=(0, 1))
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(destination / "precision-recall.png", dpi=155)
    lines += ["", "App uses outlined tiles when a reliable boundary exists and full-frame fallback otherwise. "
              "Full-frame scores one view per photo and applies the same reliable boundary when available. "
              "Tile fallback applies unfiltered multiscale tiles when no reliable outline exists. "
              "Timing excludes loading the photo and resolving the outline.",
              "", "| Model and inference | Confidence | Correct | Missed | Recall | Precision | False alarms/photo | "
              "Cover/page correct | Spine/corner correct |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, routes in summary.items():
        for inference, result in routes.items():
            for c in cutoffs:
                m = result["thresholds"][str(c)]
                groups = result["views"][str(c)]
                groupText = []
                for group in ("cover/page", "spine/corner"):
                    hits, misses = (groups.get(group, {}).get(k, 0) for k in ("tp", "fn"))
                    groupText.append(f"{hits}/{hits + misses}" if hits + misses else "No targets")
                precision = f"{m['precision']:.2%}" if m["precision"] is not None else "—"
                lines.append(f"| {title[name]} / {inference} | {c:g} | {m['tp']}/8 | {m['fn']} | {m['recall']:.1%} "
                             f"| {precision} | {m['fp_per_image']:.2f} | {' | '.join(groupText)} |")
    lines += ["", "| Model and inference | Cover/page mean | Spine/corner mean | "
              "False alarms on clean photos at 0.25 | Confirmed print matches at 0.25 |", "|---|---:|---:|---:|---:|"]
    for name, routes in summary.items():
        for inference, result in routes.items():
            viewRows = result["views"]["0.05"]
            cells = [f"{viewRows[group]['mean_ms']:.1f} ms ({viewRows[group]['photos']} photos)" if group in viewRows else "—"
                     for group in ("cover/page", "spine/corner")]
            counts = result["views"]["0.25"].values()
            clean = sum(row["clean_photo_fp"] for row in counts)
            printed = sum(row["confirmed_print_fp"] for row in counts)
            lines.append(f"| {title[name]} / {inference} | {' | '.join(cells)} | {clean} | {printed} |")
    lines += ["", "View groups use the saved photo type. The dataset has a single physical-damage label. "
              "Print attribution requires at least 0.50 IoU with a region individually marked as printed art or lettering. "
              "This count covers the tagged regions only. "
              "Each matched defect changes held-out recall by 12.5 percentage points.",
              "", "## Deployment", "", "The selection rule maximizes matched defects with at most one false alarm "
              "per photo on average. Ties favor fewer false alarms, then higher AP. Threshold and route selection "
              "use this validation set, so these scores are exploratory.", ""]
    if choice:
        lines.append(f"Selected {title[choice['model']]} with {choice['route']} at confidence {choice['confidence']:.6f}. "
                     f"It found {choice['tp']}/8 defects with {choice['fp']} false alarms over 30 photos "
                     f"({choice['precision']:.1%} precision). The app's pinned demo configuration is independent "
                     "of experiment results.")
    else:
        lines.append("No checkpoint found a defect within the false-alarm budget. The app retains its previous default.")
    if candidate:
        lines += ["", f"The highest-F1 new checkpoint was {title[candidate['model']]} using {candidate['route']} "
                  f"at {candidate['confidence']:.6f}. It found {candidate['tp']}/8 defects with {candidate['fp']} false alarms. "
                  "Alternate checkpoints can be loaded explicitly with `--weights`, `--route` and `--confidence`."]
    reference = title["demo"] if "demo" in results else title["b2"]
    lines += ["", f"The comparison sheet shows {reference} and {title[comparison]} using {route} at confidence {cutoff:.6f}.",
              "The detail sheet zooms in on all eight labeled defects and shows matched candidates down to 0.001.",
              "", "[Side-by-side examples](examples.jpg) · [All eight defect close-ups](damage-detail.jpg) · "
              "[Precision-recall curves](precision-recall.png) · "
              "[Machine-readable comparison](comparison.json)", ""]
    for name, path in checkpoints.items():
        if name in ("b2", "pilot", "demo"):
            continue
        run = path.parent.parent
        curves = Path(os.path.relpath(run / "results.png", destination)).as_posix()
        record = Path(os.path.relpath(run / "run.json", destination)).as_posix()
        metrics = requireJsonObject(run / "run.json")
        lines.append(f"- {title[name]} trained in {metrics['elapsed_seconds'] / 60:.1f} minutes with "
                     f"{metrics['peak_reserved_bytes'] / 2**30:.2f} GiB peak reserved memory. "
                     f"[Training curves]({curves}) · [Run settings]({record}).")
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Run the diagnostic first. Validation experiments are gated on the diagnostic.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sanity-train-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true", help="Score existing checkpoints without training.")
    parser.add_argument("--fresh", action="store_true", help="Also compare COCO initialization on the C3 recipe.")
    parser.add_argument("--revision", default="", help="Version a new snapshot after saving additional training close-ups.")
    args = parser.parse_args()
    if args.revision and (not args.revision.isascii() or not args.revision.isalnum()):
        parser.error("Use letters and numbers only for the revision.")
    suffix = "-" + args.revision.lower() if args.revision else ""
    destination = reportRoot.with_name(reportRoot.name + suffix)
    if args.evaluate_only:
        destination = destination.with_name(destination.name + "-evaluation")
    if suffix and sha256File(demoWeights) != demoWeightsHash:
        raise DatasetError("The current C2 demo checkpoint does not match its pinned hash.")
    manifest = prepareMix()
    sanity = modelRoot / "sanity"
    if args.evaluate_only:
        sources = sourceRows(manifest, "train", positiveOnly=True)
        if not (dataRoot / ("controlled" + suffix) / "manifest.json").is_file():
            parser.error("Evaluate-only requires an existing frozen recipe for this revision.")
    else:
        yaml, sources = prepareSanity(manifest)
        sanity = train("sanity", yaml, defaultWeights, 100, batch=5, lr0=0.002)
    if args.sanity_train_only:
        return
    if not checkSanity(sanity, sources, destination):
        raise DatasetError("The memorization diagnostic failed. Investigate before training C2 or C3.")
    controlled = prepareControlled(manifest, suffix)
    cropSettings = dict(scale=0.20, hsv_h=0.005, hsv_s=0.12, hsv_v=0.12)
    c2 = modelRoot / ("c2" + suffix)
    c3 = modelRoot / ("c3" + suffix)
    if not args.evaluate_only:
        c2 = train("c2" + suffix, controlled / "c2/data.yaml", defaultWeights, 45)
        c3 = train("c3" + suffix, controlled / "c3/data.yaml", defaultWeights, 45, **cropSettings)
    checkpoints = {"b2": defaultWeights, "pilot": pilotRun / "baseline/weights/last.pt",
                   "c2": c2 / "weights/best.pt", "c3": c3 / "weights/best.pt"}
    if suffix:
        checkpoints = {"demo": demoWeights, **checkpoints}
    if args.fresh:
        fresh = modelRoot / ("fresh" + suffix)
        if not args.evaluate_only:
            fresh = train("fresh" + suffix, controlled / "c3/data.yaml", modelRoot.parent / "pretrained/yolov8n.pt", 45, **cropSettings)
        checkpoints["fresh"] = fresh / "weights/best.pt"
    compare(manifest, controlled, checkpoints, destination)


if __name__ == "__main__":
    main()
