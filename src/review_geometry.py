"""Check alignment between two exports of the same photograph."""

# Functions in this file
# - imageFeatures()
# - alignExports()
# - transformBox()
# - boxOverlap()
# - rotateBox()

import cv2
import numpy as np
from PIL import Image


# Find photo features on a small copy while keeping its exact resized dimensions.
def imageFeatures(path, detector):
    with Image.open(path) as photo:
        preview = photo.convert("L")
        preview.thumbnail((650, 650), Image.Resampling.LANCZOS)
    points, descriptors = detector.detectAndCompute(np.asarray(preview), None)
    return preview.size, points, descriptors


# Fit on one set of features and check the transform on held-out features.
def alignExports(small, large):
    smallSize, smallPoints, smallDesc = small
    largeSize, largePoints, largeDesc = large
    if smallDesc is None or largeDesc is None or len(smallDesc) < 2:
        return None
    matches = [
        first for result in cv2.BFMatcher().knnMatch(largeDesc, smallDesc, k=2)
        if len(result) == 2
        for first, second in [result]
        if first.distance < 0.74 * second.distance
    ]
    if len(matches) < 26:
        return None
    source = np.float32([largePoints[m.queryIdx].pt for m in matches])
    target = np.float32([smallPoints[m.trainIdx].pt for m in matches])
    check = np.arange(len(matches)) % 4 == 0
    matrix, mask = cv2.estimateAffine2D(source[~check], target[~check], ransacReprojThreshold=3.0)
    if matrix is None or mask is None:
        return None
    linear = matrix[:, :2]
    scales = np.linalg.svd(linear, compute_uv=False)
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 18 or inliers.mean() < 0.65 or np.linalg.det(linear) <= 0:
        return None
    if scales[1] < 0.4 or scales[0] > 2.5 or scales[0] / scales[1] > 1.5:
        return None
    # Repeated text can line up in one corner while the rest of the photo is wrong.
    area = cv2.contourArea(cv2.convexHull(target[~check][inliers]))
    errors = np.linalg.norm(source[check] @ linear.T + matrix[:, 2] - target[check], axis=1)
    passed = errors <= 3.0
    if area / np.prod(smallSize) < 0.025 or passed.sum() < 5 or passed.mean() < 0.70:
        return None
    normalized = np.eye(3)
    normalized[:2, :] = matrix
    normalized = np.diag([1 / smallSize[0], 1 / smallSize[1], 1.0]) @ normalized
    normalized = normalized @ np.diag([*largeSize, 1.0])
    angle = np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))
    quarterTurns = int(round(angle / 90))
    return {
        "largeToSmall": normalized.tolist(),
        "quarterTurns": quarterTurns % 4 if abs(angle - quarterTurns * 90) <= 8 else 0,
        "clearOrientation": bool(abs(angle - quarterTurns * 90) <= 8),
        "fitInliers": int(inliers.sum()),
        "checkInliers": int(passed.sum()),
        "checkTotal": int(len(errors)),
    }


# Project all four box corners and keep only boxes mostly inside the other image.
def transformBox(box, matrix):
    left, top, right, bottom = box["xyxy"]
    corners = np.array([[left, top, 1], [right, top, 1], [right, bottom, 1], [left, bottom, 1]])
    points = (corners @ np.asarray(matrix).T)[:, :2]
    low, high = points.min(axis=0), points.max(axis=0)
    area = np.prod(high - low)
    low, high = low.clip(0, 1), high.clip(0, 1)
    if area <= 0 or np.prod(high - low) < 0.90 * area:
        return None
    return {"classId": box["classId"], "xyxy": [*low.tolist(), *high.tolist()]}


# Compare two rectangles in the same normalized image coordinates.
def boxOverlap(first, second):
    a, b, c, d = first
    e, f, g, h = second
    intersection = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    return intersection / ((c - a) * (d - b) + (g - e) * (h - f) - intersection)


# Rotate a normalized bounding box clockwise by whole quarter turns.
def rotateBox(box, turns):
    left, top, right, bottom = box["xyxy"]
    bounds = [
        (left, top, right, bottom),
        (1 - bottom, left, 1 - top, right),
        (1 - right, 1 - bottom, 1 - left, 1 - top),
        (top, 1 - right, bottom, 1 - left),
    ]
    return {"classId": box["classId"], "xyxy": bounds[turns % 4]}

