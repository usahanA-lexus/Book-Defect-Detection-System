"""Detect book defects on the full photo, optionally screening detections by a verified book outline."""

# Functions in this file
# - drawDetections(), savePreview(), detect(), main()

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from src.annotation_review import classes, colors
from src.book_region import acceptsPrediction, fullFrameBoundary, openPhoto, predictBoxes, selectCorners
from src.dataset_format import sha256File
from src.dataset_utils import projectRoot
from src.train import pickDevice


defaultWeights = projectRoot / "models/baseline/baseline/weights/best.pt"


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


# Run ordinary full-frame inference or ask for an optional book boundary.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=defaultWeights)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640, help="Square YOLO input size, such as 640 or 960.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--book-filter", action="store_true")
    parser.add_argument("--margin", type=float, default=0.035)
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()

