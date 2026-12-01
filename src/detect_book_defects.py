"""Detect defects on a full photo or evaluate the optional book boundary filter."""

# Functions in this file
# - drawDetections(), savePreview(), detect(), validationPhotos(), validationPhoto()
# - edgeLabel(), evaluateBoundaryFilter(), detectMain(), evaluateMain(), main()

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from src.annotation_review import classes, colors, loadJson, saveJson
from src.book_region import (
    acceptsPrediction, boxPolygon, fullFrameBoundary, openPhoto, overlapArea, predictBoxes, selectCorners,
)
from src.dataset_format import resolveInside, sha256File
from src.dataset_utils import projectRoot
from src.evaluate import matchPredictions, metrics
from src.train import pickDevice


defaultWeights = projectRoot / "models/baseline/baseline/weights/best.pt"
edgeClasses = ("tear", "chip", "crease")


# Draw full-frame detections and an optional book outline on a copy of the input.
def drawDetections(image, predictions, boundary=None, padded=None):
    preview = image.copy()
    line = max(2, round(max(image.shape[:2]) / 900))
    font = max(0.5, line * 0.26)
    if padded is not None:
        cv2.polylines(preview, [np.rint(padded).astype(np.int32)], True, (125, 200, 55), line, cv2.LINE_AA)
    if boundary is not None:
        cv2.polylines(preview, [np.rint(boundary).astype(np.int32)], True, (255, 230, 45), line * 2, cv2.LINE_AA)
        position = tuple(int(value) for value in np.rint(boundary[0]))
        cv2.putText(preview, "Book boundary", (position[0], max(24 * line, position[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (255, 230, 45), line, cv2.LINE_AA)
    for p in reversed(predictions):
        color = tuple(bytes.fromhex(colors[p["class"]][1:])[::-1])
        outline = np.rint(p["original"]).astype(np.int32)
        cv2.polylines(preview, [outline], True, color, line, cv2.LINE_AA)
        x, y = (int(value) for value in outline[0])
        label = f"{classes[p['class']]} {p['confidence']:.2f}"
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, line)
        y = max(height + 3 * line, y)
        x = max(0, min(x, preview.shape[1] - width - 3 * line))
        cv2.rectangle(preview, (x, y-height-3*line), (x+width+3*line, y), (28, 35, 42), -1)
        cv2.putText(preview, label, (x+line, y-line), cv2.FONT_HERSHEY_SIMPLEX, font, color, line, cv2.LINE_AA)
    return preview


# Write a full-frame preview to a new result directory.
def savePreview(path, image):
    ok, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Could not encode {path.name}")
    path.write_bytes(payload.tobytes())


# Score the unchanged photo once and optionally keep only book-overlapping detections.
def detect(args, *, imgsz=640):
    if args.output_dir.exists():
        raise ValueError("Choose a new output directory.")
    image = openPhoto(args.image)
    corners = selectCorners(image) if args.book_filter else None
    book, padded = fullFrameBoundary(image.shape, corners, args.margin) if corners is not None else (None, None)
    args.output_dir.mkdir(parents=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str((args.output_dir / ".ultralytics").resolve()))
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.task != "detect" or model.names != dict(enumerate(classes)):
        raise ValueError("Use a detection checkpoint with the project's eight classes.")
    predictions = predictBoxes(model, image, pickDevice(args.device), np.eye(3, dtype=np.float64),
                               args.confidence, imgsz=imgsz)
    savePreview(args.output_dir / "original-detections.jpg", drawDetections(image, predictions))
    kept = predictions
    if book is not None and padded is not None:
        kept = [p for p in predictions if acceptsPrediction(p["original"], book, padded)]
        savePreview(args.output_dir / "book-boundary.jpg", drawDetections(image, [], book, padded))
        savePreview(args.output_dir / "filtered-detections.jpg", drawDetections(image, kept, book, padded))
    retained = {id(p) for p in kept}
    audit = {
        "imageSize": [image.shape[1], image.shape[0]],
        "inferenceSize": imgsz,
        "imageSha256": sha256File(args.image),
        "checkpointSha256": sha256File(args.weights),
        "confidence": args.confidence,
        "filter": "confirmed" if book is not None else "skipped" if args.book_filter else "off",
        "margin": args.margin,
        "bookBoundary": book.tolist() if book is not None else None,
        "paddedBoundary": padded.tolist() if padded is not None else None,
        "predictions": [
            {"class": classes[p["class"]], "confidence": p["confidence"],
             "polygon": p["original"].tolist(), "retained": id(p) in retained}
            for p in predictions
        ],
    }
    (args.output_dir / "predictions.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


# Require approval for all validation reviews and evaluate the final assigned split.
def validationPhotos(reviewRoot):
    manifest = loadJson(reviewRoot / "manifest.json")
    if manifest is None:
        raise ValueError("Prepare the annotation review before scoring validation.")
    saved = loadJson(reviewRoot / "reviews.json", {})
    entries = []
    pending = 0
    for item in manifest["entries"]:
        record = saved.get(str(item["id"]), {})
        target = record.get("targetSplit", item["split"])
        if "val" in (item["split"], target) and record.get("status") != "approved":
            pending += 1
        if target == "val":
            entries.append((item, record))
    if pending:
        raise ValueError(f"{pending} validation photo reviews still need approval.")
    if not entries:
        raise ValueError("The reviewed validation set is empty.")
    return Path(manifest["source"]).parent, entries


# Load the approved image and its boxes in the same orientation used for review.
def validationPhoto(root, item, record):
    variant = item["variants"][record["variant"]]
    path = resolveInside(root, root, variant["path"])
    if sha256File(path) != variant["sha256"]:
        raise ValueError(f"Source image changed after review: {path.name}")
    image = np.ascontiguousarray(np.rot90(openPhoto(path), -record["turns"]))
    h, w = image.shape[:2]
    truth = [(box["classId"], boxPolygon(np.asarray(box["xyxy"]) * [w, h, w, h])) for box in record["boxes"]]
    signature = {"imageSha256": variant["sha256"], "turns": record["turns"], "revision": record["revision"]}
    return image, truth, signature


# Identify true chips, creases, and tears touching a buffered band around an edge.
def edgeLabel(target, book, band):
    common = overlapArea(book, target)
    if 0 < common < 0.999 * cv2.contourArea(target):
        return True
    distance = min(
        abs(cv2.pointPolygonTest(outline, tuple(map(float, point)), True))
        for outline, points in ((book, target), (target, book)) for point in points
    )
    return distance <= band


# Run the detector once per photo and derive both scores from the same predictions.
def evaluateBoundaryFilter(args, *, imgsz=640):
    root, entries = validationPhotos(args.review_dir)
    if args.output_dir.exists():
        raise ValueError("Choose a new output directory.")
    registered = loadJson(args.boundaries, {})
    if not args.select_boundaries:
        missing = sum(str(item["id"]) not in registered for item, _ in entries)
        if missing:
            raise ValueError(f"{missing} validation photos still need corner selections. Add --select-boundaries to select or skip them.")
    output = args.output_dir
    output.mkdir(parents=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str((output / ".ultralytics").resolve()))
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.task != "detect" or model.names != dict(enumerate(classes)):
        raise ValueError("Use a detection checkpoint with the project's eight classes.")
    device = pickDevice(args.device)
    thresholds = sorted(set(args.confidence))
    scores = {str(c): {m: Counter(tp=0, fp=0, fn=0) for m in ("original", "filtered")} for c in thresholds}
    edges = {str(c): defaultdict(Counter, {name: Counter(gt=0, original=0, filtered=0, lost=0)
                                          for name in edgeClasses}) for c in thresholds}
    photos = []
    examples = 0
    for item, record in entries:
        key = str(item["id"])
        image, truth, signature = validationPhoto(root, item, record)
        saved = registered.get(key, {})
        if saved.get("signature") != signature:
            if not args.select_boundaries:
                raise ValueError(f"Missing or stale corner selection for {item['source']}. Rerun with --select-boundaries.")
            print(f"Confirm the outline or click corners for {item['source']}. Esc skips filtering for this photo.", flush=True)
            selection = selectCorners(image)
            saved = {"signature": signature, "corners": selection.tolist() if selection is not None else None}
            registered[key] = saved
            args.boundaries.parent.mkdir(parents=True, exist_ok=True)
            saveJson(args.boundaries, registered)
        book, padded = (None, None) if saved["corners"] is None else fullFrameBoundary(image.shape, saved["corners"], args.margin)
        predictions = predictBoxes(model, image, device, np.eye(3, dtype=np.float64), thresholds[0], imgsz=imgsz)
        accepted = [
            p for p in predictions if book is None or padded is None or acceptsPrediction(p["original"], book, padded)
        ]
        near = {}
        if book is not None:
            band = max(1, min(np.ptp(book, axis=0)) * args.margin)
            near = {
                j: classes[cid] for j, (cid, target) in enumerate(truth)
                if classes[cid] in edgeClasses and edgeLabel(target, book, band)
            }
        changes = {}
        for c in thresholds:
            confidence = str(c)
            missingIds = {}
            for mode, candidates in (("original", predictions), ("filtered", accepted)):
                active = [p for p in candidates if p["confidence"] >= c]
                matched, missingIds[mode] = matchPredictions(active, truth)
                scores[confidence][mode].update(tp=len(matched), fp=len(active) - len(matched), fn=len(missingIds[mode]))
            lost = missingIds["filtered"] - missingIds["original"]
            changes[confidence] = {
                "lostGroundTruth": [dict(label=j + 1, defectClass=classes[truth[j][0]], edge=j in near) for j in sorted(lost)],
                "predictionsRemoved": sum(p["confidence"] >= c for p in predictions) - sum(p["confidence"] >= c for p in accepted),
            }
            for j, name in near.items():
                edges[confidence][name].update(gt=1, original=j not in missingIds["original"],
                                               filtered=j not in missingIds["filtered"], lost=j in lost)
        if book is not None and examples < 6 and changes[str(thresholds[-1])]["predictionsRemoved"]:
            savedPred = [p for p in accepted if p["confidence"] >= thresholds[-1]]
            savePreview(output / f"{key}-filtered.jpg", drawDetections(image, savedPred, book, padded))
            examples += 1
        photos.append({"source": item["source"], "id": item["id"], "bookConfirmed": book is not None,
                       "signature": signature, "labels": len(truth), "thresholds": changes})
    summary = {
        "images": len(photos), "bookBoundariesConfirmed": sum(p["bookConfirmed"] for p in photos),
        "groundTruthBoxes": sum(p["labels"] for p in photos), "checkpointSha256": sha256File(args.weights),
        "imageSize": imgsz, "nmsIou": 0.7, "matchIou": 0.5, "margin": args.margin,
        "scores": {c: {m: metrics(counts) for m, counts in group.items()} for c, group in scores.items()},
        "edgeDefectsOnConfirmedPhotos": {
            c: {name: {**stats, "originalRecall": stats["original"] / stats["gt"] if stats["gt"] else None,
                       "filteredRecall": stats["filtered"] / stats["gt"] if stats["gt"] else None}
                for name, stats in group.items()}
            for c, group in edges.items()
        },
        "photos": photos,
    }
    saveJson(output / "results.json", summary)
    print(json.dumps(summary["scores"], indent=2))
    return summary


# Run ordinary full-frame inference or ask for an optional book boundary.
def detectMain(argv):
    parser = argparse.ArgumentParser(description="Detect defects on one photo.",
                                     epilog="Use python -m src.detect_book_defects evaluate --help for validation scoring.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=defaultWeights)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640, help="Square YOLO input size, such as 640 or 960.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--book-filter", action="store_true")
    parser.add_argument("--margin", type=float, default=0.035)
    args = parser.parse_args(argv)
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("Image size must be a positive multiple of 32.")
    if not 0 < args.confidence <= 1 or not 0 <= args.margin <= 0.25:
        parser.error("Confidence must be above zero and at most one. Margin must be from 0 to 0.25.")
    try:
        audit = detect(args, imgsz=args.imgsz)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    saved = sum(p["retained"] for p in audit["predictions"])
    print(f"Saved full-frame results in {args.output_dir}. Filter {audit['filter']}. Detections retained: {saved}.")


# Use the approved validation labels and fixed confidence cutoffs.
def evaluateMain(argv):
    parser = argparse.ArgumentParser(prog="python -m src.detect_book_defects evaluate",
                                     description="Compare full-frame validation results with and without the filter.")
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/annotation-review")
    parser.add_argument("--boundaries", type=Path)
    parser.add_argument("--select-boundaries", action="store_true")
    parser.add_argument("--weights", type=Path, default=defaultWeights)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, nargs="+", default=[0.001, 0.25])
    parser.add_argument("--imgsz", type=int, default=640, help="Square YOLO input size, such as 640 or 960.")
    parser.add_argument("--margin", type=float, default=0.035)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("Image size must be a positive multiple of 32.")
    if not all(0 < c <= 1 for c in args.confidence) or not 0 <= args.margin <= 0.25:
        parser.error("Set confidence above zero and at most one, and margin from 0 to 0.25.")
    if args.boundaries is None:
        args.boundaries = args.review_dir / "validation-book-boundaries.json"
    try:
        evaluateBoundaryFilter(args, imgsz=args.imgsz)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(1, "\nStopped. Saved corner choices can be used in a new output directory.\n")


# Route one-photo inference and validation scoring through the same module.
def main():
    args = sys.argv[1:]
    if args and args[0] == "evaluate":
        evaluateMain(args[1:])
    else:
        detectMain(args)


if __name__ == "__main__":
    main()
