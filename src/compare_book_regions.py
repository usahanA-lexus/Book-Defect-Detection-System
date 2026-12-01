"""Compare original, cropped, and filtered predictions from an existing checkpoint."""

# Functions in this file
# - matchPredictions(), metrics(), drawExample(), compare(), main()

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.annotation_review import classes, loadJson
from src.book_region import acceptsPrediction, boxPolygon, cropBook, findBook, openPhoto, overlapArea, predictBoxes, project, transformBoxes
from src.dataset_format import resolveInside, sha256File
from src.dataset_inspection import Box
from src.dataset_utils import projectRoot
from src.train import pickDevice


modes = ("original", "cropped", "cropped_filtered")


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


# Show one condition with its predictions, the verified book edge, and its scores.
def drawExample(sheet, image, boundary, predictions, correct, missed, title, x):
    photo = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    w, h = photo.size
    photo.thumbnail((395, 470), Image.Resampling.LANCZOS)
    ox, oy = x + (395 - photo.width) // 2, 70
    sheet.paste(photo, (ox, oy))
    draw = ImageDraw.Draw(sheet)
    label = ImageFont.load_default(size=13)
    heading = ImageFont.load_default(size=19)
    for points, color in [(boundary, "#61d5ff")]:
        poly = [(ox + a * photo.width / w, oy + b * photo.height / h) for a, b in points]
        draw.line(poly + [poly[0]], fill=color, width=2)
    for i in reversed(range(min(12, len(predictions)))):
        pred = predictions[i]
        color = "#6ff6a0" if i in correct else "#ff9851"
        xy = [(ox + a * photo.width / w, oy + b * photo.height / h) for a, b in pred["input"]]
        draw.line(xy + [xy[0]], fill=color, width=2)
        draw.text((max(x, min(xy[0][0], x + 300)), max(70, xy[0][1] - 17)),
                  f"{classes[pred['class']]} {pred['confidence']:.2f}", font=label, fill=color,
                  stroke_width=2, stroke_fill="#1d2934")
    draw.text((x, 35), title, font=heading, fill="#1a3040")
    draw.text((x, 56), f"{len(correct)} TP   {len(predictions)-len(correct)} FP   {len(missed)} FN", font=label, fill="#304c61")


# Score the three approaches on the same review revisions and original labels.
def compare(args):
    reviewRoot = args.review_dir
    manifest = loadJson(reviewRoot / "manifest.json")
    reviews = loadJson(reviewRoot / "reviews.json")
    accepted = loadJson(args.corners)
    if not accepted or not reviews:
        raise ValueError("The pilot requires approved photo reviews and independently selected corners.")
    entries = {str(e["id"]): e for e in manifest["entries"]}
    source = Path(manifest["source"]).parent
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / ".ultralytics"))
    from ultralytics import YOLO, __version__
    model = YOLO(str(args.weights))
    if model.task != "detect" or model.names != dict(enumerate(classes)):
        raise ValueError("Use a detection checkpoint with the eight project classes.")
    device = pickDevice(args.device)
    total = {str(c): {mode: Counter(tp=0, fp=0, fn=0, outside_fp=0) for mode in modes} for c in (0.001, 0.25)}
    originalFilterOnly = {threshold: Counter(tp=0, fp=0, fn=0) for threshold in total}
    cases = []
    for key, confirmed in accepted.items():
        item, state = entries[key], reviews[key]
        variant = item["variants"][state["variant"]]
        if (
            state["status"] != "approved" or state["revision"] != confirmed["revision"]
            or item["source"] != confirmed["source"] or state["variant"] != confirmed["variant"]
            or state["turns"] != confirmed["turns"] or variant["sha256"] != confirmed["image_sha256"]
        ):
            raise ValueError(f"Review changed for photo {key}. Confirm the corners again.")
        path = resolveInside(source, source, variant["path"])
        if sha256File(path) != variant["sha256"]:
            raise ValueError(f"The pixels changed for photo {key}.")
        image = np.ascontiguousarray(np.rot90(openPhoto(path), -state["turns"]))
        h, w = image.shape[:2]
        chosen = np.asarray(confirmed["corners"], dtype=np.float32) * np.asarray([w - 1, h - 1], dtype=np.float32)
        region = cropBook(image, chosen, margin=args.margin, straighten=args.straighten, maskBackground=True)
        auto = findBook(image)
        autoIou = None
        if auto is not None:
            common = overlapArea(auto, region.corners)
            autoIou = common / (cv2.contourArea(auto) + cv2.contourArea(region.corners) - common)
        labels = [Box(b["classId"], tuple(b["xyxy"])) for b in state["boxes"]]
        truth = [(b.classId, boxPolygon(np.asarray(b.xyxy) * [w, h, w, h])) for b in labels]
        transformed, issues = transformBoxes(labels, image.shape, region)
        originalPred = predictBoxes(model, image, device, np.eye(3, dtype=np.float64), 0.001)
        cropPred = predictBoxes(model, region.image, device, region.inverse, 0.001)
        filteredPred = [p for p in cropPred if acceptsPrediction(p["input"], region.boundary, region.marginBoundary)]
        originalMargin = project(region.marginBoundary, region.inverse)
        datum = {
            "id": int(key), "source": item["source"], "split": item["split"], "truth": len(truth),
            "originalSize": [w, h], "cropSize": list(region.image.shape[1::-1]),
            "autoCorners": auto.tolist() if auto is not None else None,
            "autoIou": autoIou,
            "exportLabelsKept": len(transformed), "exportLabelsNeedingReview": issues, "thresholds": {},
        }
        boundaryOutline = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boundaryOutline.thumbnail((820, 600), Image.Resampling.LANCZOS)
        outline = ImageDraw.Draw(boundaryOutline)
        for points, color in [(region.corners, "#61f7a5"), (auto, "#ffe65e")]:
            if points is not None:
                shape = [(x * boundaryOutline.width / w, y * boundaryOutline.height / h) for x, y in points]
                outline.line(shape + [shape[0]], fill=color, width=2)
        boundaryOutline.save(output / f"{key}-boundary.jpg", quality=92)
        for threshold in (0.001, 0.25):
            caption = str(threshold)
            datum["thresholds"][caption] = {}
            sourceFiltered = [
                p for p in originalPred if p["confidence"] >= threshold
                and acceptsPrediction(p["original"], region.corners, originalMargin)
            ]
            sourceMatches, sourceMissed = matchPredictions(sourceFiltered, truth)
            originalFilterOnly[caption].update(
                tp=len(sourceMatches), fp=len(sourceFiltered) - len(sourceMatches), fn=len(sourceMissed)
            )
            sheet = Image.new("RGB", (1220, 560), "#f1f4f8")
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 7), f"{item['source']} | conf {threshold} | Cyan = book edge, green = match, orange = false detection",
                      font=ImageFont.load_default(size=17), fill="#172936")
            for index, (mode, pool) in enumerate(zip(modes, (originalPred, cropPred, filteredPred))):
                active = [p for p in pool if p["confidence"] >= threshold]
                correct, missed = matchPredictions(active, truth)
                row = {
                    "tp": len(correct), "fp": len(active) - len(correct), "fn": len(missed),
                    "outside_fp": sum(i not in correct and not acceptsPrediction(p["original"], region.corners, originalMargin)
                                      for i, p in enumerate(active)),
                }
                total[caption][mode].update(row)
                datum["thresholds"][caption][mode] = metrics(row)
                drawExample(sheet, image if index == 0 else region.image,
                            region.corners if index == 0 else region.boundary, active, correct, missed,
                            mode.replace("_", " ").title(), 10 + index * 405)
            sheet.save(output / f"{key}-conf-{caption}.jpg", quality=92)
        cases.append(datum)
        print(f"{key}  {len(truth)} labels  automatic outline IoU {autoIou}")
    summary = {
        "images": len(cases), "groundTruthBoxes": sum(row["truth"] for row in cases), "weightsSha256": sha256File(args.weights),
        "experiment": {"imgsz": 640, "nmsIou": 0.7, "margin": args.margin, "straighten": args.straighten,
                       "minPaddedOverlap": 0.35, "ultralytics": __version__, "device": device},
        "counts": {threshold: {mode: metrics(values) for mode, values in group.items()} for threshold, group in total.items()},
        "filterWithoutCropping": {threshold: metrics(values) for threshold, values in originalFilterOnly.items()},
        "photos": cases,
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["counts"], indent=2))


# Load explicit manual corner records and run the fixed-checkpoint comparison.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/annotation-review")
    parser.add_argument("--corners", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=projectRoot / "models/baseline/baseline/weights/best.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--margin", type=float, default=0.035)
    parser.add_argument("--straighten", action="store_true")
    compare(parser.parse_args())


if __name__ == "__main__":
    main()

