"""Propose and verify a book region, then crop photos, labels, and predictions."""

# Functions in this file
# - orderCorners(), validateCorners(), findBook(), selectCorners(), cropBook()
# - boxPolygon(), project(), overlapArea(), acceptsPrediction(), transformBoxes()
# - bufferedOutline(), fullFrameBoundary(), openPhoto(), predictBoxes()
# - drawDetections(), savePreview(), main()

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import cv2
import numpy as np

from src.annotation_review import classes, colors
from src.dataset_inspection import Box, parseBox
from src.preprocess import yoloRow


@dataclass
class Region:
    image: np.ndarray
    corners: np.ndarray
    forward: np.ndarray
    inverse: np.ndarray
    boundary: np.ndarray
    marginBoundary: np.ndarray


# Return four points in clockwise order, starting near the top left.
def orderCorners(corners):
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    middle = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - middle[1], points[:, 0] - middle[0])
    ordered = points[np.argsort(angles)]
    return np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)


# Reject crossed, degenerate, and off-image selections before cropping.
def validateCorners(corners, shape):
    points = np.asarray(corners, dtype=np.float32)
    h, w = shape[:2]
    if points.shape != (4, 2) or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > [w - 1, h - 1]):
        raise ValueError("Select four corners inside the photo.")
    points = orderCorners(points)
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < max(16, h * w * 0.005):
        raise ValueError("The four corners must enclose a convex book region.")
    return points


# Expand the verified polygon by a round, pixel-sized buffer within the image.
def bufferedOutline(shape, boundary, pad):
    book = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(book, np.rint(boundary).astype(np.int32), 255)
    if pad:
        distance = cv2.distanceTransform(255 - book, cv2.DIST_L2, cv2.DIST_MASK_5)
        book = np.where(distance <= pad, 255, 0).astype(np.uint8)
    outlines, _ = cv2.findContours(book, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        raise ValueError("The accepted book region falls outside the image.")
    return cv2.convexHull(max(outlines, key=cv2.contourArea)).reshape(-1, 2).astype(np.float32)


# Build the prediction filter directly in the original photo coordinates.
def fullFrameBoundary(shape, corners, margin=0.035):
    if not 0 <= margin <= 0.25:
        raise ValueError("The margin must be from 0 to 0.25.")
    boundary = validateCorners(corners, shape)
    pad = round(float(min(np.ptp(boundary, axis=0))) * margin)
    return boundary, bufferedOutline(shape, boundary, pad)


# Look for a large four-sided contour with evidence along all four edges.
def findBook(image):
    h, w = image.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    view = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    vh, vw = gray.shape
    candidates = []
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    for low, high, gap in [(45, 135, 5), (25, 85, 9)]:
        edges = cv2.Canny(blurred, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((gap, gap), dtype=np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:35]:
            hull = cv2.convexHull(contour)
            size = cv2.contourArea(hull) / (vh * vw)
            if size < 0.14 or size > 0.92:
                continue
            polygon = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            points = orderCorners(polygon)
            # A whole side sitting on the frame is likely a clipped book.
            atEdge = np.column_stack((points < 3, points > [vw - 4, vh - 4]))
            if np.any(atEdge.sum(axis=0) > 1):
                continue
            evidence = []
            for a, b in zip(points, np.roll(points, -1, axis=0)):
                xs, ys = np.rint(np.linspace(a, b, 60)).astype(int).T
                evidence.append(float(np.mean(distance[ys, xs] <= 4)))
            if min(evidence) >= 0.40 and np.mean(evidence) >= 0.67:
                candidates.append((0.58 * size + 0.42 * np.mean(evidence), points))
    if not candidates:
        return None
    candidates.sort(key=lambda c: -c[0])
    score, best = candidates[0]
    for otherScore, other in candidates[1:]:
        if otherScore < score - 0.12:
            break
        intersection = overlapArea(best, other)
        if intersection < 0.83 * (cv2.contourArea(best) + cv2.contourArea(other) - intersection):
            return None
    return best * np.array([w / vw, h / vh], dtype=np.float32)


# Let a reviewer inspect the automatic outline or click four corners themselves.
def selectCorners(image):
    h, w = image.shape[:2]
    scale = min(1.0, 1200 / w, 800 / h)
    view = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    vh, vw = view.shape[:2]
    proposal = findBook(image)
    clicks = []
    window = "Select the four book corners"

    def record(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4 and y < vh:
            clicks.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, record)
    try:
        while True:
            frame = cv2.copyMakeBorder(view, 0, 55, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            if proposal is not None and not clicks:
                outline = np.rint(proposal * [vw / w, vh / h]).astype(np.int32)
                cv2.polylines(frame, [outline], True, (0, 215, 255), 2)
            for x, y in clicks:
                cv2.circle(frame, (x, y), 5, (70, 255, 120), -1)
            if len(clicks) == 4:
                cv2.polylines(frame, [np.rint(orderCorners(clicks)).astype(np.int32)], True, (70, 255, 120), 2)
            cv2.putText(frame, "Click 4 corners. Enter confirms your clicks. A confirms yellow outline.",
                        (8, vh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.putText(frame, "R clears clicks. Esc skips the boundary.", (8, vh + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1)
            cv2.imshow(window, frame)
            key = cv2.waitKey(25) & 255
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                clicks.clear()
            if key == ord("a") and proposal is not None and not clicks:
                return validateCorners(proposal, image.shape)
            if key in (10, 13) and len(clicks) == 4:
                try:
                    return validateCorners(np.asarray(clicks) * [w / vw, h / vh], image.shape)
                except ValueError:
                    clicks.clear()
    finally:
        cv2.destroyAllWindows()


# Draw full-frame detections and an optional book outline on a copy of the input.
def drawDetections(image, predictions, boundary=None, padded=None, *, classNames=classes, precision=2):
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
        label = f"{classNames[p['class']]} {p['confidence']:.{precision}f}"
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


# Crop an explicitly accepted region and optionally straighten or resize it.
def cropBook(image, corners, *, margin=0.035, straighten=False, maxSide=None, maskBackground=True):
    if not 0 <= margin <= 0.25 or (maxSide is not None and maxSide < 32):
        raise ValueError("Margin must be from 0 to 0.25 and size must be at least 32 pixels.")
    corners = validateCorners(corners, image.shape)
    h, w = image.shape[:2]
    if straighten:
        a, b, c, d = corners
        width = max(np.linalg.norm(b - a), np.linalg.norm(c - d))
        height = max(np.linalg.norm(d - a), np.linalg.norm(c - b))
        pad = round(min(width, height) * margin)
        inner = np.array([[pad, pad], [pad + width, pad], [pad + width, pad + height], [pad, pad + height]],
                         dtype=np.float32)
        forward = cv2.getPerspectiveTransform(corners, inner)
        size = (int(np.ceil(width)) + 2 * pad + 1, int(np.ceil(height)) + 2 * pad + 1)
    else:
        span = np.ptp(corners, axis=0)
        pad = round(float(min(span)) * margin)
        x, y = np.maximum(0, np.floor(corners.min(axis=0)) - pad).astype(int)
        right, bottom = np.minimum([w, h], np.ceil(corners.max(axis=0)) + pad + 1).astype(int)
        forward = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float64)
        size = (int(right - x), int(bottom - y))
    if maxSide is not None and max(size) > maxSide:
        ratio = maxSide / max(size)
        newSize = (max(1, round(size[0] * ratio)), max(1, round(size[1] * ratio)))
        forward = np.diag([newSize[0] / size[0], newSize[1] / size[1], 1]) @ forward
        pad = round(pad * ratio)
        size = newSize
    crop = cv2.warpPerspective(image, forward, size, flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    boundary = project(corners, forward)
    # Fill the padded hull so displayed pixels and the prediction filter use the same boundary.
    marginBoundary = bufferedOutline(crop.shape, boundary, pad)
    if maskBackground:
        book = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(book, marginBoundary.astype(np.int32), 255)
        crop[book == 0] = 114
    return Region(crop, corners, forward, np.linalg.inv(forward), boundary, marginBoundary)


# Convert an axis-aligned box to a convex polygon.
def boxPolygon(box):
    left, top, right, bottom = box
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)


# Map points between the original, cropped, and resized image coordinates.
def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)


# Return the area common to two convex polygons.
def overlapArea(first, second):
    return max(0.0, float(cv2.intersectConvexConvex(
        np.asarray(first, dtype=np.float32), np.asarray(second, dtype=np.float32)
    )[0]))


# Keep book-centered boxes and boxes with substantial overlap in the edge buffer.
def acceptsPrediction(polygon, book, paddedBook, *, minOverlap=0.35):
    polygon = np.asarray(polygon, dtype=np.float32)
    area = cv2.contourArea(polygon)
    center = tuple(float(value) for value in polygon.mean(axis=0))
    return area > 0 and (cv2.pointPolygonTest(book, center, False) >= 0 or overlapArea(polygon, paddedBook) >= minOverlap * area)


# Project labels into the exported crop and report labels requiring another review.
def transformBoxes(boxes, originalShape, region, *, minVisible=0.5):
    h, w = originalShape[:2]
    ch, cw = region.image.shape[:2]
    kept, needsReview = [], []
    for index, box in enumerate(boxes, 1):
        pixels = boxPolygon(np.asarray(box.xyxy) * [w, h, w, h])
        mapped = project(pixels, region.forward)
        area = cv2.contourArea(mapped)
        included, clipped = cv2.intersectConvexConvex(mapped, region.marginBoundary)
        visible = float(np.clip(included / area, 0, 1)) if area else 0
        if visible < minVisible or clipped is None:
            needsReview.append({"label": index, "status": "excluded", "visibleFraction": round(visible, 3)})
            continue
        points = clipped.reshape(-1, 2)
        x, y = points.min(axis=0) / [cw, ch]
        r, b = points.max(axis=0) / [cw, ch]
        left, top, right, bottom = np.clip([x, y, r, b], 0, 1)
        kept.append(Box(box.classId, (float(left), float(top), float(right), float(bottom))))
        if visible < 0.99:
            needsReview.append({"label": index, "status": "partial", "visibleFraction": round(visible, 3)})
    return kept, needsReview


# Decode a photo in its encoded pixel coordinates, including paths with spaces.
def openPhoto(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


# Run the detector and keep each prediction's polygon in both coordinate systems.
def predictBoxes(model, image, device, inverse, confidence, *, imgsz=640):
    outcome = model.predict(image, imgsz=imgsz, conf=confidence, iou=0.7, max_det=300, rect=False, device=device, verbose=False)[0]
    boxes = outcome.boxes
    if boxes is None:
        return []
    predictions = []
    for values, score, cid in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
        outline = boxPolygon(values)
        predictions.append({
            "input": outline, "original": project(outline, inverse),
            "class": int(cid), "confidence": float(score),
        })
    return sorted(predictions, key=lambda box: -box["confidence"])


# Save a reviewed crop and a new YOLO label file in a separate directory.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--straighten", action="store_true")
    parser.add_argument("--size", type=int)
    parser.add_argument("--margin", type=float, default=0.035)
    parser.add_argument("--weights", type=Path, help="Optionally run a defect checkpoint on the confirmed crop.")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--filter", action="store_true", help="Filter predictions using the buffered book boundary.")
    parser.add_argument("--keep-frame", action="store_true", help="Run filtered inference on the full photo.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory for this crop.")
    if not 0 < args.confidence <= 1 or (args.filter and args.weights is None):
        parser.error("Confidence must be above zero and at most one. Filtering needs a checkpoint.")
    if args.keep_frame and not args.filter:
        parser.error("Use --filter with --keep-frame.")
    image = openPhoto(args.image)
    corners = selectCorners(image)
    if corners is None:
        print("Crop skipped.")
        return
    region = cropBook(image, corners, margin=args.margin, straighten=args.straighten, maxSide=args.size)
    boxes, review = [], []
    if args.labels:
        names = dict(enumerate(classes))
        original = [parseBox(row, names) for row in args.labels.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
        boxes, review = transformBoxes(original, image.shape, region)
    args.output_dir.mkdir(parents=True)
    ok, encoded = cv2.imencode(".png", region.image)
    if not ok:
        raise RuntimeError("Could not encode the selected crop.")
    (args.output_dir / "crop.png").write_bytes(encoded.tobytes())
    if args.labels:
        (args.output_dir / "crop.txt").write_text("".join(yoloRow(box) + "\n" for box in boxes), encoding="utf-8")
    (args.output_dir / "crop.json").write_text(json.dumps({
        "corners": corners.tolist(), "forward": region.forward.tolist(),
        "boundary": region.boundary.tolist(), "marginBoundary": region.marginBoundary.tolist(),
        "labelsNeedingReview": review,
    }, indent=2), encoding="utf-8")
    if args.weights:
        from src.train import pickDevice

        os.environ.setdefault("YOLO_CONFIG_DIR", str((args.output_dir / ".ultralytics").resolve()))
        from ultralytics import YOLO

        model = YOLO(str(args.weights))
        if model.task != "detect" or model.names != dict(enumerate(classes)):
            parser.error("Use a detection checkpoint with the project's eight classes.")
        inferenceImage = image if args.keep_frame else region.image
        inverse = np.eye(3, dtype=np.float64) if args.keep_frame else region.inverse
        predictions = predictBoxes(model, inferenceImage, pickDevice(args.device), inverse, args.confidence)
        annotated = inferenceImage.copy()
        detected = []
        for p in predictions:
            cropPolygon = project(p["original"], region.forward) if args.keep_frame else p["input"]
            if args.filter and not acceptsPrediction(cropPolygon, region.boundary, region.marginBoundary):
                continue
            result = {"class": classes[p["class"]], "confidence": p["confidence"],
                      "originalPolygon": p["original"].tolist(), "cropPolygon": cropPolygon.tolist()}
            detected.append(result)
            pixels = np.rint(p["input"]).astype(np.int32)
            cv2.polylines(annotated, [pixels], True, (90, 230, 140), 2)
            cv2.putText(annotated, f"{result['class']} {p['confidence']:.2f}",
                        (int(pixels[0, 0]), max(18, int(pixels[0, 1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 230, 140), 2)
        (args.output_dir / "predictions.json").write_text(json.dumps(detected, indent=2), encoding="utf-8")
        ok, preview = cv2.imencode(".jpg", annotated)
        if ok:
            (args.output_dir / "detected.jpg").write_bytes(preview.tobytes())
    print(f"Saved {args.output_dir}. Labels needing review: {len(review)}")


if __name__ == "__main__":
    main()

