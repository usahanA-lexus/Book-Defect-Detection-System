"""Compare fixed inference methods on the frozen comic validation set."""

# Functions in this file
# - suppress(), suppressCloseCenters(), fuse(), edgeTargets(), score(), operatingPoint(), validate()
# - combineTta(), edgeProposals(), runContours(), checkCandidates(), finish(), writeReport()
# - presetMetrics(), drawPresetComparison(), reproducePresets(), main()

from itertools import groupby
from pathlib import Path
from time import perf_counter
import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.annotation_review import requireJsonObject, saveJson
from src.book_region import drawDetections, boxPolygon, savePreview
from src.comic_inspection import (
    comicPresets, demoWeights, finalConfidence, finalWeights, finalWeightsHash,
)
from src.comic_training import loadRouteImage, modelRoot, pilot, reportRoot, scoringInputs, sourceRows
from src.compare_curated import taxonomyMatches
from src.dataset_format import DatasetError, sha256File
from src.physical_damage import detectSource
from src.review_geometry import boxOverlap
from src.train import pickDevice

import torch
from torchvision.ops import box_iou, nms


output = reportRoot.parent / "comic-inference-comparison"
candidateFolder = reportRoot.parent / "comic-candidate-test-2026-12-02"
duplicateIou = 0.55
mapIous = np.linspace(0.5, 0.95, 10)
weights = {"C3-r2": finalWeights, "C2": demoWeights, "C3": modelRoot / "c3/weights/best.pt",
           "Fresh v8n": modelRoot / "fresh/weights/best.pt"}
passes = {
    "C3-r2": ("C3-r2", {}), "C2": ("C2", {}), "C3": ("C3", {}), "Fresh v8n": ("Fresh v8n", {}),
    "C3-r2 TTA": ("C3-r2", {"augment": True}), "C3-r2 flip": ("C3-r2", {"flip": True}),
    "C3-r2 960": ("C3-r2", {"imgsz": 960}),
}
combinations = {
    "C3-r2 NMS 0.55": (("C3-r2",), "nms"),
    "C2 + C3-r2 NMS": (("C2", "C3-r2"), "nms"),
    "C2 + C3-r2 WBF": (("C2", "C3-r2"), "wbf"),
    "C3 + C3-r2 NMS": (("C3", "C3-r2"), "nms"),
    "C3 + C3-r2 WBF": (("C3", "C3-r2"), "wbf"),
    "C3-r2 640 + 960": (("C3-r2", "C3-r2 960"), "nms"),
}


# Use overlap-based suppression while retaining nearby boxes with distinct footprints.
def suppress(boxes, scores, threshold=duplicateIou):
    keep = nms(boxes, scores, threshold)[:300]
    return boxes[keep], scores[keep]


# Only suppress a high-overlap box if its center is also close to the stronger box.
def suppressCloseCenters(boxes, scores):
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    size = boxes[:, 2:] - boxes[:, :2]
    distance = (center[:, None] - center[None, :]).abs()
    scale = torch.minimum(size[:, None], size[None, :])
    duplicate = (box_iou(boxes, boxes) >= duplicateIou) & (distance <= .20 * scale).all(dim=2)
    used = torch.zeros(len(boxes), dtype=torch.bool)
    selected = []
    for index in scores.argsort(descending=True).tolist():
        if not used[index]:
            selected.append(index)
            used |= duplicate[index]
            if len(selected) == 300:
                break
    keep = torch.tensor(selected, dtype=torch.long)
    return boxes[keep], scores[keep]


# Fuse overlapping boxes from different checkpoints, preserving unmatched detections.
def fuse(members):
    coords = torch.cat([sample[0] for sample in members])
    scores = torch.cat([sample[1] for sample in members])
    if not len(coords):
        return coords, scores
    # Precompute cross-model overlaps. Each cluster takes at most one vote per model.
    sources = torch.cat([torch.full((len(row[0]),), index) for index, row in enumerate(members)])
    overlap = box_iou(coords, coords)
    order = scores.argsort(descending=True)
    used = torch.zeros(len(scores), dtype=torch.bool)
    combined = []
    confidence = []
    for i in order.tolist():
        if used[i]:
            continue
        group = [i]
        for model in range(len(members)):
            if model == sources[i]:
                continue
            eligible = order[(sources[order] == model) & ~used[order] & (overlap[i, order] >= duplicateIou)]
            if len(eligible):
                group.append(int(eligible[0]))
        used[group] = True
        score = scores[group]
        combined.append((coords[group] * score[:, None]).sum(dim=0) / score.sum())
        confidence.append(score.mean())
    return suppress(torch.stack(combined), torch.stack(confidence))


# Label ground truth next to the independently saved book outline.
def edgeTargets(boxes, geometry):
    if geometry["mode"] != "Saved outline + tiles":
        return set()
    outline = np.asarray(geometry["region"][0], dtype=np.float32)
    band = 0.02 * min(np.linalg.norm(outline - np.roll(outline, 1, axis=0), axis=1))
    near = set()
    for index, box in enumerate(boxes):
        points = boxPolygon(box)
        samples = np.concatenate([points, (points + np.roll(points, 1, axis=0)) / 2, points.mean(axis=0)[None]])
        distances = [cv2.pointPolygonTest(outline, (float(x), float(y)), True) for x, y in samples]
        if min(distances) <= band and max(distances) >= -band:
            near.add(index)
    return near


# Score one ranked stream with the same one-to-one overlap convention as the saved baseline.
def score(samples, truths, edgeIds):
    from ultralytics.utils.metrics import ap_per_class

    records = []
    matches, confidences, targetClasses = [], [], []
    seen = set()
    for (boxes, scores, elapsed), (actual, ids, image) in zip(samples, truths, strict=True):
        overlap = box_iou(actual, boxes).numpy()
        pcls, gcls = np.zeros(len(boxes), dtype=int), np.zeros(len(actual), dtype=int)
        flags = np.zeros((len(boxes), len(mapIous)), dtype=bool)
        primary = {}
        for index, threshold in enumerate(mapIous):
            matched = taxonomyMatches(overlap, pcls, gcls, threshold, classAware=False)
            if index == 0:
                primary = matched
            flags[list(matched), index] = True
        matches.append(flags)
        confidences.append(scores.numpy())
        targetClasses.append(gcls)
        seen.update(ids[i] for i in primary.values())
        records.append({"image": image, "inference_ms": elapsed,
                        "predictions": [{"score": float(conf), "xyxy": box, "target": ids[primary[i]] if i in primary else None}
                                        for i, (box, conf) in enumerate(zip(boxes.tolist(), scores.tolist()))]})
    scores = np.concatenate(confidences)
    targets = np.concatenate(targetClasses)
    ap = ap_per_class(np.concatenate(matches), scores, np.zeros(len(scores)), targets)[5]
    flat = sorted((p for row in records for p in row["predictions"]), key=lambda p: -p["score"])
    points = []
    recovered = set()
    for i, proposal in enumerate(flat):
        if proposal["target"] is not None:
            recovered.add(proposal["target"])
        if i + 1 == len(flat) or flat[i + 1]["score"] != proposal["score"]:
            n = len(recovered)
            points.append({"confidence": proposal["score"], "correct": n, "fp": i + 1 - n,
                           "fp_per_photo": (i + 1 - n) / len(records), "precision": n / (i + 1), "recall": n / len(targets),
                           "defects": sorted(recovered), "edge_defects": sorted(recovered & edgeIds)})
    if ap.size:
        ap50, ap5095 = float(ap[:, 0].mean()), float(ap.mean())
    else:
        ap50, ap5095 = 0.0, 0.0
    empty = {"confidence": 1.0, "correct": 0, "fp": 0, "fp_per_photo": 0, "precision": 0, "recall": 0,
             "defects": [], "edge_defects": []}
    atDemo = next((point for point in reversed(points) if point["confidence"] >= finalConfidence), empty)
    return {"map50": ap50, "map50_95": ap5095, "median_ms": float(np.median([v[2] for v in samples])),
            "demo_cutoff": atDemo | {"confidence": finalConfidence}, "at_19_fp": operatingPoint(points, empty, 19),
            "at_30_fp": operatingPoint(points, empty, 30), "ever_recovered": sorted(seen), "frames": records}


# Favor distinct matches and then fewer false alarms within the predeclared budget.
def operatingPoint(points, empty, budget):
    allowed = (point for point in points if point["fp"] <= budget and point["correct"])
    return max(allowed, key=lambda p: (p["correct"], -p["fp"]), default=empty)


# Run one warmed full-frame pass per variant and reuse those outputs for ensembles.
def validate(sources, geometry, *, selected=None):
    from ultralytics import YOLO

    device = pickDevice("auto")
    activePasses = passes if selected is None else {name: passes[name] for name in selected}
    activeCombinations = combinations if selected is None else {}
    models = {name: YOLO(str(weights[name])) for name in sorted({v[0] for v in activePasses.values()})}
    for name, model in models.items():
        if model.task != "detect" or model.names != {0: "physical_damage"}:
            raise DatasetError(f"{name} must be a one-class detection checkpoint.")
    if not callable(getattr(models["C3-r2"].model, "_predict_augment", None)):
        raise DatasetError("The installed C3-r2 model does not expose augmented inference.")
    streams = {name: [] for name in (*activePasses, *activeCombinations)}
    truths, catalog, edges = [], {}, set()
    for index, source in enumerate(sources):
        image = loadRouteImage(source)
        height, width = image.shape[:2]
        name = source["image"].name
        info = geometry[name]
        actual = torch.tensor([label.xyxy for _, label in source["physical"]], dtype=torch.float32).reshape(-1, 4)
        actual *= torch.tensor([width, height, width, height])
        ids = [f"D{len(catalog) + i + 1:02d}" for i in range(len(actual))]
        near = edgeTargets(actual.tolist(), info)
        for i, (identifier, box) in enumerate(zip(ids, actual.tolist())):
            catalog[identifier] = {"image": name, "view": info["view"], "xyxy": box, "verified_edge": i in near}
        edges.update(ids[i] for i in near)
        truths.append((actual, ids, name))
        for method, (checkpoint, options) in activePasses.items():
            if index == 0:
                detectSource(models[checkpoint], image, False, device, region=info["region"], **options)
            if isinstance(device, int):
                torch.cuda.synchronize(device)
            started = perf_counter()
            boxes, scores, _, _ = detectSource(models[checkpoint], image, False, device, region=info["region"], **options)
            if isinstance(device, int):
                torch.cuda.synchronize(device)
            streams[method].append((boxes, scores, 1000 * (perf_counter() - started)))
        for method, (names, combine) in activeCombinations.items():
            members = [streams[model][-1] for model in names]
            started = perf_counter()
            if combine == "wbf":
                boxes, scores = fuse(members)
            else:
                boxes, scores = suppress(torch.cat([row[0] for row in members]), torch.cat([row[1] for row in members]))
            streams[method].append((boxes, scores, sum(row[2] for row in members) + 1000 * (perf_counter() - started)))
        if (index + 1) % 10 == 0:
            print(f"Full-frame inference completed for {index + 1}/{len(sources)} validation photos.", flush=True)
    results = {method: score(samples, truths, edges) for method, samples in streams.items()}
    baseline = results["C3-r2"]["demo_cutoff"]
    if (baseline["correct"], baseline["fp"]) != (1, 19):
        raise DatasetError("The validation rerun did not reproduce the deployed baseline (1 TP, 19 FP).")
    return results, truths, catalog, edges


# Look for locally recessed edge segments supported by Canny contours.
def edgeProposals(image, outline):
    scale = min(1.0, 1100 / max(image.shape[:2]))
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    gray = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    outline = np.asarray(outline, dtype=np.float32) * scale
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 130)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    supported = np.zeros_like(edges)
    cv2.drawContours(supported, [line for line in contours if cv2.arcLength(line, False) >= 14], -1, 255, 1)
    sideLengths = np.linalg.norm(outline - np.roll(outline, 1, axis=0), axis=1)
    band = max(8, round(float(min(sideLengths)) * .045))
    offsets = np.arange(-band, band + 1, dtype=np.float32)
    boxes, confidence = [], []
    for start, end in zip(outline, np.roll(outline, -1, axis=0)):
        vector = end - start
        length = np.linalg.norm(vector)
        if length < 36:
            continue
        inward = np.array([-vector[1], vector[0]], dtype=np.float32) / length
        count = max(18, round(float(length) / 3))
        anchors = start + np.linspace(0, 1, count, dtype=np.float32)[:, None] * vector
        grid = anchors[:, None, :] + offsets[None, :, None] * inward
        strip = cv2.remap(supported, grid[:, :, 0], grid[:, :, 1], cv2.INTER_NEAREST) > 0
        order = np.argsort(np.abs(offsets))
        offset = offsets[order[np.argmax(strip[:, order], axis=1)]]
        present = strip.any(axis=1)
        centered = present & (np.abs(offset) <= max(2, band * .23))
        if centered.mean() < .45:
            continue
        dent = present & (offset >= max(3, band * .22))
        boundaries = np.flatnonzero(np.diff(np.r_[False, dent, False]))
        for first, last in boundaries.reshape(-1, 2):
            if last - first < 3 or last - first > count * .30:
                continue
            left = centered[max(0, first - 7):first].any() or first <= 2
            right = centered[last:min(count, last + 7)].any() or last >= count - 2
            if not (left and right):
                continue
            extent = float(np.max(offset[first:last]))
            p, q = anchors[max(0, first - 1)], anchors[min(count - 1, last)]
            corners = np.array([p - inward * 2, q - inward * 2, p + inward * (extent + 3), q + inward * (extent + 3)])
            low = np.maximum(0, (corners.min(axis=0) - 2) / scale)
            high = np.minimum([image.shape[1], image.shape[0]], (corners.max(axis=0) + 2) / scale)
            if np.all(high > low):
                boxes.append([*low, *high])
                confidence.append(min(.99, extent / band * .75 + .15 * min((last - first) / 10, 1)))
    return suppress(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                    torch.tensor(confidence, dtype=torch.float32))


# Evaluate contours only on verified outlines and retain the full denominator.
def runContours(sources, geometry, truths, edges):
    samples = []
    covered = 0
    for source in sources:
        entry = geometry[source["image"].name]
        if entry["mode"] != "Saved outline + tiles":
            samples.append((torch.empty((0, 4)), torch.empty(0), 0))
            continue
        covered += 1
        image = loadRouteImage(source)
        started = perf_counter()
        boxes, scores = edgeProposals(image, entry["region"][0])
        samples.append((boxes, scores, 1000 * (perf_counter() - started)))
    return score(samples, truths, edges) | {"verified_outlines": covered,
                                           "all_proposals": sum(len(row[0]) for row in samples)}


# Compare existing candidate predictions with one focused crop or stricter NMS.
def checkCandidates():
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    from ultralytics import YOLO

    candidates = requireJsonObject(candidateFolder / "predictions.json")
    model = YOLO(str(finalWeights))
    device = pickDevice("auto")
    crops = {3: (.37, .15, 1, .92), 8: (0, .42, .70, 1), 26: (.68, 0, 1, 1)}
    canvas = Image.new("RGB", (1040, 1760), "#f3e8f1")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    data = {}
    for position, identifier in enumerate((2, 9, 3, 8, 26)):
        row = next(item for item in candidates["images"] if item["row"] == identifier)
        path = candidateFolder / row["original"]
        if sha256File(path) != row["original_sha256"]:
            raise DatasetError(f"Candidate photo {identifier:02d} changed after the full-frame run.")
        with Image.open(path) as original:
            image = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(original).convert("RGB")), cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        before = row["detections"]
        points = torch.tensor([v["xyxy"] for v in before], dtype=torch.float32).reshape(-1, 4)
        scores = torch.tensor([v["confidence"] for v in before], dtype=torch.float32)
        if identifier in crops:
            crop = tuple(round(v * side) for v, side in zip(crops[identifier], (width, height, width, height)))
            coords, values, _, _ = detectSource(model, image, False, device, views=[crop])
            active = values >= finalConfidence
            coords, values = coords[active], values[active]
            a, b, c, d = crop
            assert all(a <= x < z <= c + .002 and b <= y < t <= d + .002 for x, y, z, t in coords.tolist())
            caption = "One targeted close-up, mapped to original"
            overlaps = []
        else:
            coords, values = suppress(points, scores)
            crop = None
            pairIou = box_iou(points, points)
            overlaps = [float(pairIou[i, j]) for i in range(len(points)) for j in range(i + 1, len(points))]
            caption = "Class-agnostic NMS at IoU 0.55"
        after = [{"xyxy": box, "confidence": conf} for box, conf in zip(coords.tolist(), values.tolist())]
        data[str(identifier).zfill(2)] = {"before": before, "after": after, "crop_xyxy": crop,
                                         "maximum_pair_iou": max(overlaps, default=None)}
        y = position * 350
        draw.text((12, y + 4), f"{identifier:02d} | {row['description']}", fill="#40233b", font=font)
        for index, predictions in enumerate((before, after)):
            detections = [{"class": 0, "original": boxPolygon(v["xyxy"]), "confidence": v["confidence"]} for v in predictions]
            annotated = drawDetections(image, detections, classNames=("Damage candidate",), precision=3)
            if index == 1 and crop is not None:
                cv2.rectangle(annotated, (crop[0], crop[1]), (crop[2] - 1, crop[3] - 1), (40, 180, 255), 2)
            preview = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            preview.thumbnail((496, 290))
            x = index * 520 + 10
            draw.text((x, y + 29), "Deployed full-frame result" if index == 0 else caption, fill="#40233b", font=font)
            canvas.paste(preview, (x, y + 54))
    canvas.save(output / "candidate-comparison.jpg", quality=92)
    saveJson(output / "candidate-results.json", data)
    return data


# Align each stream's validation operating point at score 0.50 before taking the union.
def combineTta(results, truths, edges, *, centerGate=False):
    standard = results["C3-r2"]
    augmented = results["C3-r2 TTA"]
    anchors = (finalConfidence, augmented["at_19_fp"]["confidence"])
    samples = []
    for base, tta in zip(standard["frames"], augmented["frames"], strict=True):
        started = perf_counter()
        boxes, scores = [], []
        for frame, anchor in zip((base, tta), anchors):
            boxes.extend(p["xyxy"] for p in frame["predictions"])
            scores.extend(p["score"] / (p["score"] + anchor) for p in frame["predictions"])
        deduplicate = suppressCloseCenters if centerGate else suppress
        coords, values = deduplicate(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                    torch.tensor(scores, dtype=torch.float32))
        elapsed = base["inference_ms"] + tta["inference_ms"] + 1000 * (perf_counter() - started)
        samples.append((coords, values, elapsed))
    result = score(samples, truths, edges)
    return result | {"anchors": {"C3-r2": anchors[0], "C3-r2 TTA": anchors[1]}}


# Finish the exploratory comparison without touching any deployed model or frozen split.
def finish(results, sources, geometry, truths, catalog, edges):
    results["C3-r2 + TTA rescaled union"] = combineTta(results, truths, edges)
    results["C3-r2 + TTA center-gated union"] = combineTta(results, truths, edges, centerGate=True)
    results["OpenCV edge contours"] = runContours(sources, geometry, truths, edges)
    candidates = checkCandidates()
    ranked = sorted(results, key=lambda name: (-results[name]["at_30_fp"]["correct"],
                                                results[name]["at_30_fp"]["fp"],
                                                -results[name]["map50"], results[name]["median_ms"]))
    chosen = ranked[0]
    best = results[chosen]["at_30_fp"]
    if chosen in passes:
        family, options = passes[chosen]
        config = {"models": [family], "imgsz": options.get("imgsz", 640),
                  "augment": options.get("augment", False), "flip": options.get("flip", False), "iou": 0.70}
    elif chosen in combinations:
        members, mode = combinations[chosen]
        config = {"models": list(dict.fromkeys(passes[member][0] for member in members)),
                  "passes": [dict(passes[member][1], checkpoint=passes[member][0]) for member in members],
                  "combine": mode, "iou": duplicateIou}
    elif chosen in ("C3-r2 + TTA rescaled union", "C3-r2 + TTA center-gated union"):
        config = {"models": ["C3-r2"], "imgsz": 640, "passes": [{"augment": False}, {"augment": True}],
                  "combine": "rescaled_confidence_nms", "iou": duplicateIou, "anchors": results[chosen]["anchors"]}
        if chosen.endswith("center-gated union"):
            config["maximum_center_offset_fraction"] = .20
    else:
        config = {"method": "independent OpenCV contour proof of concept", "requires_verified_outline": True}
    checkpointHashes = {name: sha256File(path) for name, path in weights.items()}
    config["checkpoints"] = {name: {"path": weights[name].relative_to(Path.cwd()).as_posix(), "sha256": checkpointHashes[name]}
                             for name in config.get("models", [])}
    nextLower = max((p["score"] for row in results[chosen]["frames"] for p in row["predictions"]
                     if p["score"] < best["confidence"]), default=0.001)
    cutoff = (best["confidence"] + nextLower) / 2 if best["correct"] else best["confidence"]
    saveJson(output / "best-candidate.json", config | {"name": chosen, "confidence": cutoff,
                                                       "validation_result": best, "budget": 30,
                                                       "route": "full-frame" if "models" in config else "contours",
                                                       "changes_deployed_app": False})
    saveJson(output / "comparison.json", {"ranked": ranked, "results": results, "defect_catalog": catalog,
                                          "edge_defects": sorted(edges), "checkpoint_sha256": checkpointHashes})
    writeReport(results, catalog, edges, candidates, ranked, cutoff)


# Write one ranked comparison containing fixed and matched-budget evidence.
def writeReport(results, catalog, edges, candidates, ranked, savedCutoff):
    winner = ranked[0]
    point = results[winner]["at_30_fp"]
    baseline = results["C3-r2"]["demo_cutoff"]
    formatIds = lambda identifiers: ", ".join(identifiers) or "—"
    paragraphs = ["# Comic defect inference comparison", "",
                  f"At the deployed cutoff of **{finalConfidence:.6f}**, C3-r2 reproduced **1/8 correct with 19 false positives**. "
                  f"The top validation configuration within 30 false positives was **{winner}**, which recovered "
                  f"**{point['correct']}/8** with **{point['fp']} false positives**. Its matched defects were "
                  f"{formatIds(point['defects'])}. The saved candidate uses confidence **{savedCutoff:.6f}**, "
                  "which is within the same interval of predicted scores. The deployed settings remain in place.",
                  "",
                  "Each method used the 30 frozen validation photos and their eight ground-truth defects from one physical comic. "
                  "Matches require one-to-one IoU ≥ 0.50. Model inputs were full-frame for validation. Standard, flipped, scaled and "
                  "augmented detections were scored in original-image coordinates. Inference time is median latency excluding image decode. "
                  "Ensemble latencies sum member passes and combination time.", "",
                  "Ranked by correct matches, then fewer false positives, then mAP@50 and latency. Each method chooses a cutoff "
                  "under each budget. A dash for cutoff means the method produced zero usable operating points with a correct match "
                  "within that budget. Dashes for precision indicate no accepted predictions. Both budgets cover all 30 photos. "
                  "The final column shows the lowest false-positive count at which a method found two distinct labels, even above budget.", "",
                  "| Method | Cutoff, ≤30 FP | Correct / 8 | Unique labels | Edge labels | FP | FP/photo | Precision | Recall | mAP@50 | ms/photo | Correct / FP at ≤19 | FP to reach 2 |",
                  "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ranked:
        result = results[name]
        p = result["at_30_fp"]
        strict = result["at_19_fp"]
        cutoff = f"{p['confidence']:.6f}" if p["correct"] else "—"
        precision = f"{p['precision']:.1%}" if p["correct"] else "—"
        ordered = sorted((box for frame in result["frames"] for box in frame["predictions"]), key=lambda box: -box["score"])
        detections = 0
        distinct = set()
        two = "—"
        for _, group in groupby(ordered, key=lambda box: box["score"]):
            for box in group:
                detections += 1
                if box["target"] is not None:
                    distinct.add(box["target"])
            if len(distinct) >= 2:
                two = str(detections - len(distinct))
                break
        paragraphs.append(f"| {name} | {cutoff} | {p['correct']} | {formatIds(p['defects'])} | {formatIds(p['edge_defects'])} | "
                          f"{p['fp']} | {p['fp_per_photo']:.2f} | {precision} | {p['recall']:.1%} | "
                          f"{result['map50']:.2%} | {result['median_ms']:.1f} | {strict['correct']} / {strict['fp']} | {two} |")
    paragraphs += ["", f"The deployed C3-r2 matched {formatIds(baseline['defects'])} at its fixed cutoff. "
                   f"The winning method newly recovered {formatIds(sorted(set(point['defects']) - set(baseline['defects'])))} "
                   f"and dropped {formatIds(sorted(set(baseline['defects']) - set(point['defects'])))} relative to that baseline. "
                   "Cutoffs chosen on this validation set are exploratory.",
                   "", "## Which defects the models located", "",
                   "The table shows matches across the full scored confidence range. The budget table above shows which matches "
                   "survive the false-positive limit.", "",
                   "| Method | All matched label IDs at any scored confidence |",
                   "| --- | --- |"]
    for name in ranked:
        paragraphs.append(f"| {name} | {formatIds(results[name]['ever_recovered'])} |")
    paragraphs += ["", f"Verified edge labels ({len(edges)}/8) lie within 2% of the shorter outline side or cross the edge. "
                   "IDs use the original image and pixel box coordinates.", "",
                   "| Defect ID | View | Original photo ID | Original x1, y1, x2, y2 | Verified edge |",
                   "| --- | --- | --- | --- | --- |"]
    for identifier, entry in catalog.items():
        coordinates = ", ".join(str(round(v)) for v in entry["xyxy"])
        paragraphs.append(f"| {identifier} | {entry['view']} | `{Path(entry['image']).stem}` | "
                          f"{coordinates} | {'Yes' if entry['verified_edge'] else '—'} |")
    contours = results["OpenCV edge contours"]
    paragraphs += ["", "## Method notes", "",
                   "- Class-agnostic union uses IoU 0.55. Fusion averages coordinates weighted by confidence, with one contribution "
                   "per model in a cluster and no required agreement. Standard and 960 px passes use full frames. The small combined-scale "
                   "method uses one 640 and one 960 pass.",
                   "- The standard + TTA union was a follow-up after the single passes recovered different labels. It rescales their "
                   "scores so their respective operating cutoffs both map to 0.50. The center-gated variant also requires center offsets "
                   "within 20% of the smaller box dimensions before suppression. Selection used the same small validation set.",
                   f"- OpenCV sampled Canny contours near {contours['verified_outlines']}/30 verified outlines and proposed "
                   f"{contours['all_proposals']} locally recessed segments. Its score is geometric salience. Closed splits that leave "
                   "the silhouette intact are hard for this method to identify.",
                   "- The optional YOLOv8s run was left for a full budget. No local v8s checkpoint was available and a comparable "
                   "45-epoch run would exceed the deadline priority. No training or new data collection was used in this comparison.",
                   "", "## Candidate photo diagnostics", "",
                   "These five photos are unlabeled external examples. They were inspected separately from validation and used once per "
                   "targeted crop. The crop experiment used the same checkpoint, 640 px input and confidence 0.173405.",
                   "", "| Photo | Existing boxes | After NMS or close-up | Detail |", "| --- | ---: | ---: | --- |"]
    for identifier, row in candidates.items():
        info = (f"Maximum pair IoU {row['maximum_pair_iou']:.3f}; second pass at IoU 0.55"
                if row["maximum_pair_iou"] is not None else "One fixed crop returned to full photo coordinates")
        paragraphs.append(f"| {identifier} | {len(row['before'])} | {len(row['after'])} | {info} |")
    paragraphs += ["", "The retained boxes on 02 and 09 covered the same visible chip and staple-area split as the original overlaps. "
                   "The close-up in 03 still produced zero boxes on the visible split. Photo 08 lost the gutter box and still produced "
                   "zero boxes on the main water stain. Photo 26 lost the broad printed-artwork box and produced zero boxes in the "
                   "targeted strip. These are visual observations rather than scored matches."]
    paragraphs += ["", "[Candidate comparisons](candidate-comparison.jpg) · [Saved configuration](best-candidate.json) · "
                   "[Metrics and per-image predictions](comparison.json) · [Candidate coordinates](candidate-results.json)", ""]
    (output / "README.md").write_text("\n".join(paragraphs), encoding="utf-8")


# Summarize one fixed cutoff and retain the coordinates and IoU of every match.
def presetMetrics(result, catalog, confidence):
    kept = {row["image"]: [p for p in row["predictions"] if p["score"] >= confidence] for row in result["frames"]}
    matches = []
    for name, predictions in kept.items():
        for pred in predictions:
            identifier = pred["target"]
            if identifier is not None:
                truth = catalog[identifier]
                if truth["image"] != name:
                    raise DatasetError("A prediction was matched to a label on a different photograph.")
                iou = box_iou(torch.tensor([pred["xyxy"]]), torch.tensor([truth["xyxy"]])).item()
                matches.append(pred | {"image": name, "truth_xyxy": truth["xyxy"], "iou": iou})
    if len({p["target"] for p in matches}) != len(matches) or any(p["iou"] < 0.50 for p in matches):
        raise DatasetError("Expected distinct, one-to-one matches at IoU 0.50.")
    total = sum(map(len, kept.values()))
    metrics = {"confidence": confidence, "tp": len(matches), "fp": total - len(matches),
               "precision": len(matches) / total if total else 0.0, "recall": len(matches) / len(catalog),
               "map50": result["map50"], "map50_95": result["map50_95"],
               "median_ms": result["median_ms"], "matches": matches}
    return metrics, kept


# Show the same full photograph and two close-ups across all three presets.
def drawPresetComparison(path, image, name, catalog, presets):
    original = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    full = (0, 0, *original.size)
    targets = [catalog[identifier]["xyxy"] for identifier in ("D04", "D05")]
    crops = [full] + [(max(0, int(x1) - 70), max(0, int(y1) - 65), min(full[2], int(x2) + 70),
                       min(full[3], int(y2) + 65)) for x1, y1, x2, y2 in targets]
    heading = ImageFont.load_default(size=25)
    small = ImageFont.load_default(size=19)
    label = ImageFont.load_default(size=17)
    canvas = Image.new("RGB", (1960, 1140), "#eef0f3")
    draw = ImageDraw.Draw(canvas)
    draw.text((22, 15), "Detective Comics #554 · Same validation photograph and source coordinates", font=heading, fill="#152234")
    draw.text((22, 49), "Green: ground truth or IoU match  |  Red: unmatched prediction  |  Counts cover all 30 validation photos",
              font=small, fill="#2d465d")
    truth = [{"xyxy": item["xyxy"], "target": key} for key, item in catalog.items() if item["image"] == name]
    columns = [("Ground truth", None, truth)] + [(key, metrics, kept[name]) for key, (metrics, kept) in presets.items()]
    for column, (title, metrics, boxes) in enumerate(columns):
        left = 22 + column * 486
        draw.text((left, 88), title, font=heading, fill="#152234")
        subtitle = ("D03, D04 and D05" if metrics is None
                    else f'{metrics["tp"]}/8 matched · {metrics["fp"]} FP · cutoff {metrics["confidence"]:.6f}')
        draw.text((left, 124), subtitle, font=small, fill="#2d465d")
        for crop, top, height, caption in zip(crops, (172, 628, 885), (422, 220, 220),
                                              ("Full photograph", "D04 · lower margin", "D05 · right page edge"), strict=True):
            draw.text((left, top - 24), caption, font=small, fill="#152234")
            x0, y0, xEnd, yEnd = crop
            view = original.crop(crop)
            scale = min(456 / view.width, height / view.height)
            view = view.resize((round(view.width * scale), round(view.height * scale)), Image.Resampling.LANCZOS)
            overlay = ImageDraw.Draw(view)
            for box in boxes:
                x1, y1, x2, y2 = box["xyxy"]
                if x2 <= x0 or x1 >= xEnd or y2 <= y0 or y1 >= yEnd:
                    continue
                rect = (max(0, (x1 - x0) * scale), max(0, (y1 - y0) * scale),
                        min(view.width - 1, (x2 - x0) * scale), min(view.height - 1, (y2 - y0) * scale))
                text = box["target"] or "FP"
                if "score" in box:
                    text += f' {box["score"]:.3f}'
                color = "#55ecc0" if box["target"] else "#ff827f"
                overlay.rectangle(rect, outline=color, width=3)
                textWidth = overlay.textlength(text, font=label)
                x = max(0, min(rect[0], view.width - textWidth - 6))
                y = max(0, rect[1] - 21) if box["target"] else min(rect[3], view.height - 21)
                overlay.rectangle((x, y, x + textWidth + 6, y + 21), fill="#182426")
                overlay.text((x + 3, y + 1), text, font=label, fill=color)
            canvas.paste(view, (left, top))
    canvas.save(path, quality=93)


# Independently rerun just the two inference routes needed to verify the shipping presets.
def reproducePresets(sources, geometry, folder):
    results, _, catalog, _ = validate(sources, geometry, selected=("C3-r2", "C3-r2 TTA"))
    tta = results["C3-r2 TTA"]
    presetLabels = {"c3-r2": ("Standard C3-r2", {"D05"}), "balanced-tta": ("Balanced TTA", {"D04"}),
                    "high-tta": ("High-sensitivity TTA", {"D04", "D05"})}
    presets = {}
    for key, (label, identifiers) in presetLabels.items():
        preset = comicPresets[key]
        result = tta if preset.augment else results["C3-r2"]
        metrics, kept = presetMetrics(result, catalog, preset.confidence)
        if (metrics["tp"], metrics["fp"]) != preset.validation or {p["target"] for p in metrics["matches"]} != identifiers:
            raise DatasetError(f"Validation did not reproduce {label} at {preset.confidence}.")
        presets[label] = (metrics, kept)
    high = presets["High-sensitivity TTA"][0]
    sameImage = {p["image"] for p in high["matches"]}
    if len(sameImage) != 1:
        raise DatasetError("Expected both matched labels on the same validation photo.")
    predicted = torch.tensor([p["xyxy"] for p in high["matches"]])
    upper = min(p["score"] for p in high["matches"])
    confidence = high["confidence"]
    lower = max(p["score"] for frame in tta["frames"] for p in frame["predictions"] if p["score"] < confidence)
    if not lower < confidence <= upper:
        raise DatasetError("The saved sensitivity preset lies outside the reproduced score interval.")
    name = sameImage.pop()
    image = loadRouteImage(next(row for row in sources if row["image"].name == name))
    folder.mkdir(parents=True, exist_ok=True)
    drawPresetComparison(folder / "tta-comparison.jpg", image, name, catalog, presets)
    saveJson(folder / "tta-validation.json", {"photos": len(sources), "defects": len(catalog), "match_iou": 0.50,
             "network_input": 640, "nms_iou": 0.70, "boundary_filter_requested": True,
             "checkpoint_sha256": finalWeightsHash, "validation_manifest_sha256": sha256File(pilot / "manifest.json"),
             "high_sensitivity_bounds": {"lower_exclusive": lower, "upper_inclusive": upper},
             "high_sensitivity_prediction_pair_iou": box_iou(predicted[:1], predicted[1:]).item(),
             "presets": {key: metrics for key, (metrics, _) in presets.items()}})
    print(f"Reproduced three comic presets at {folder}", flush=True)


# Run the validation-only comparison with existing checkpoints.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tta-presets", action="store_true", help="Reproduce the three fixed comic app operating points.")
    args = parser.parse_args()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output / ".ultralytics"))
    if sha256File(finalWeights) != finalWeightsHash:
        raise DatasetError("The C3-r2 checkpoint does not match the deployed hash.")
    manifest = requireJsonObject(pilot / "manifest.json")
    sources, geometry = scoringInputs(sourceRows(manifest, "val"), useOriginal=True)
    if len(sources) != 30 or sum(len(s["physical"]) for s in sources) != 8:
        raise DatasetError("Expected 30 validation photos and eight labels.")
    if args.tta_presets:
        reproducePresets(sources, geometry, output.parent / "comic-tta-final")
        return
    results, truths, catalog, edges = validate(sources, geometry)
    finish(results, sources, geometry, truths, catalog, edges)
    print(f"Saved ranked experiment at {output / 'README.md'}")


if __name__ == "__main__":
    main()
