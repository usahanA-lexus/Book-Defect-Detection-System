
"""Compare the two curated baseline runs, then score only the selected model on test."""

# Functions in this file
# - countDetections(), score(), trainingRuns(), chooseModel(), percent()
# - writeComparison(), compare(), taxonomyMatches(), scoreTaxonomy(), drawTaxonomyExamples(), main()

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from src.annotation_review import loadJson, saveJson, verifyFrozen
from src.book_region import boxPolygon, openPhoto, predictBoxes
from src.dataset_format import DatasetError, sha256File
from src.dataset_inspection import labelFor, parseBox
from src.dataset_utils import projectRoot
from src.evaluate import evalData, evaluate, matchPredictions, metrics, reportPath
from src.train import pickDevice


sizes = {"A1": 640, "A2": 960}
thresholds = (0.001, 0.25)
sizeLabels = ("<8", "8–<16", "16–<32", "≥32")


# Count correct detections and size-specific recall on the same source-coordinate boxes.
def countDetections(model, dataset, images, imageSize, device):
    scores = {str(c): Counter(tp=0, fp=0, fn=0) for c in thresholds}
    sizeTotals = [0] * len(sizeLabels)
    sizeMatches = {str(c): [0] * len(sizeLabels) for c in thresholds}
    byImage = []
    inverse = np.eye(3, dtype=np.float64)

    for path in images:
        image = openPhoto(path)
        h, w = image.shape[:2]
        rows = labelFor(path, dataset.yamlPath.parent).read_text(encoding="utf-8").splitlines()
        boxes = [parseBox(row, dataset.names) for row in rows if row.strip()]
        bounds = [np.asarray(b.xyxy) * [w, h, w, h] for b in boxes]
        truth = [(b.classId, boxPolygon(rect)) for b, rect in zip(boxes, bounds)]
        shortSides = [min(rect[2] - rect[0], rect[3] - rect[1]) * 640 / max(w, h) for rect in bounds]
        bins = [sum(side >= limit for limit in (8, 16, 32)) for side in shortSides]
        for index in bins:
            sizeTotals[index] += 1
        predictions = predictBoxes(model, image, device, inverse, thresholds[0], imgsz=imageSize)
        frame = {"image": path.name, "targets": [], "predictions": [], "counts": {}}
        for c in thresholds:
            threshold = str(c)
            active = [p for p in predictions if p["confidence"] >= c]
            matched, missed = matchPredictions(active, truth)
            counts = Counter(tp=len(matched), fp=len(active) - len(matched), fn=len(missed))
            frame["counts"][threshold] = metrics(counts)
            scores[threshold].update(counts)
            for i, index in enumerate(bins):
                sizeMatches[threshold][index] += int(i not in missed)
        for box, rect, side in zip(boxes, bounds, shortSides):
            frame["targets"].append({"class_id": box.classId, "xyxy": rect.tolist(), "short_side_at_640": side})
        for p in predictions:
            frame["predictions"].append({"class_id": p["class"], "score": p["confidence"],
                                         "xyxy": [*p["original"][0].tolist(), *p["original"][2].tolist()]})
        byImage.append(frame)

    return {
        "counts": {c: metrics(counts) for c, counts in scores.items()},
        "size_recall": {
            c: {key: {"matched": found, "total": total, "recall": found / total if total else None}
                for key, found, total in zip(sizeLabels, foundBins, sizeTotals)}
            for c, foundBins in sizeMatches.items()
        },
        "images": byImage,
    }


# Score one model with YOLO’s AP metrics and fixed-threshold square-input counts.
def score(datasetPath, weights, split, imageSize, batch, device, output):
    args = argparse.Namespace(dataset=datasetPath, weights=weights, split=split, imgsz=imageSize, batch=batch,
                              device=device, conf=thresholds[0], outputDir=output)
    results = loadJson(output / "evaluation.json")
    if results is None:
        output, results = evaluate(args)
    elif (results["checkpoint_sha256"], results["dataset_yaml_sha256"], results["split"],
          results["evaluation"]["image_size"]) != (sha256File(weights), sha256File(datasetPath), split, imageSize):
        raise DatasetError(f"Existing evaluation does not match the current run: {output}")

    countsPath = output / "detection-counts.json"
    counts = loadJson(countsPath)
    if counts is None:
        from ultralytics import YOLO

        dataset, images, _ = evalData(datasetPath, split)
        counts = countDetections(YOLO(str(weights)), dataset, images, imageSize, pickDevice(device))
        saveJson(countsPath, counts)
    return results | {"fixed_threshold": counts["counts"], "size_recall": counts["size_recall"]}


# Confirm both checkpoints came from the intended pair of controlled training runs.
def trainingRuns(dataset, runPaths):
    runs = {}
    for model, path in runPaths.items():
        run = loadJson(path / "run.json")
        weights = path / "weights" / "best.pt"
        if run is None or not weights.is_file() or not (path / "results.csv").is_file():
            raise DatasetError(f"Finish {model} training before evaluating: {path}")
        if run["training"]["imgsz"] != sizes[model] or run["dataset_yaml_sha256"] != sha256File(dataset / "data.yaml"):
            raise DatasetError(f"{model} does not match the planned resolution and frozen dataset.")
        runs[model] = run | {"checkpoint": reportPath(weights), "checkpoint_sha256": sha256File(weights)}

    a, b = runs.values()
    shared = [{k: v for k, v in run["training"].items() if k != "imgsz"} for run in (a, b)]
    if shared[0] != shared[1] or a["weights_sha256"] != b["weights_sha256"]:
        raise DatasetError("Use the same initialization and training settings for A1 and A2.")
    return runs


# Decide on validation mAP@50–95, with mAP@50 and lower resolution as tie-breakers.
def chooseModel(validation):
    return max(sizes, key=lambda key: (validation[key]["overall"]["map50_95"],
                                      validation[key]["overall"]["map50"], -sizes[key]))


# Display rates consistently across the report tables.
def percent(value):
    return f"{value:.2%}" if value is not None else "—"


# Publish metrics, size-specific recall, and the final test for the locked model.
def writeComparison(report, runs, validation, selected, test, crossSize):
    other = next(model for model in sizes if model != selected)
    gap = (validation[selected]["overall"]["map50_95"] - validation[other]["overall"]["map50_95"]) * 100
    lines = [
        "# Curated YOLOv8n resolution comparison", "",
        f"**{selected} ({sizes[selected]} px) was selected on validation.** "
        "The selection uses validation mAP@50–95, then mAP@50 and lower resolution for ties. "
        "Only the selected model was evaluated on the held-out test set.", "",
        f"The validation mAP@50–95 gap was **{gap:.4f} percentage points**. "
        "Both models were trained with one seed and scored on 30 validation photos.", "",
        "Both runs used the same pretrained weights, frozen 100/30/30 dataset, "
        f"seed {runs['A1']['training']['seed']}, {runs['A1']['training']['epochs']} epochs, "
        f"and batch {runs['A1']['training']['batch']}. "
        "The book-boundary filter remains available for a later inference comparison.", "",
        "## Validation", "",
        "| Model | mAP@50 | mAP@50–95 | YOLO precision / recall | Precision / recall at 0.25 | TP / FP / FN at 0.25 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, result in validation.items():
        scores = result["overall"]
        counts = result["fixed_threshold"]["0.25"]
        modelRates = f"{percent(scores['precision'])} / {percent(scores['recall'])}"
        fixedRates = f"{percent(counts['precision'])} / {percent(counts['recall'])}"
        lines.append(f"| {model} | {percent(scores['map50'])} | {scores['map50_95']:.4%} | "
                     f"{modelRates} | {fixedRates} | {counts['tp']} / {counts['fp']} / {counts['fn']} |")
    lines.extend([
        "", "YOLO precision and recall are class averages at the best mean F1 point on its curves. "
        "This precision can be high when the model makes very few detections, so read it alongside recall and the raw counts. "
        "Fixed-threshold counts use one same-class match per target at IoU ≥ 0.50. "
        "YOLO AP uses its standard validation loader. Fixed-threshold counts use square inputs for both runs.",
        "", "### Validation recall by defect size", "",
        "Each cell gives correct / labeled boxes at the stated confidence. "
        "Size uses the projected short side at 640 px for both models, keeping the denominators fixed.",
        "", "| Short side (px) | A1 at 0.001 | A2 at 0.001 | A1 at 0.25 | A2 at 0.25 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label in sizeLabels:
        cells = []
        for c in thresholds:
            for model in sizes:
                count = validation[model]["size_recall"][str(c)][label]
                cells.append(f"{count['matched']} / {count['total']}")
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines.extend(["", "The smallest validation bin has few examples, so its results carry substantial uncertainty."])
    if crossSize:
        lines.extend(["", "### Validation with the other inference size", "",
                      "| Training run | Inference size | mAP@50 | mAP@50–95 |",
                      "| --- | ---: | ---: | ---: |"])
        for model, scores in crossSize.items():
            lines.append(f"| {model} | {scores['evaluation']['image_size']} | "
                         f"{percent(scores['overall']['map50'])} | {percent(scores['overall']['map50_95'])} |")

    lines.extend(["", "## Training resources", "",
                  "| Model | Time (min) | Peak GPU allocated (GiB) | Peak GPU reserved (GiB) |",
                  "| --- | ---: | ---: | ---: |"])
    for model, run in runs.items():
        resources = run["resources"]
        caches = (resources["peak_allocated_bytes"], resources["peak_reserved_bytes"])
        memory = [f"{amount / 2**30:.2f}" if amount is not None else "—" for amount in caches]
        lines.append(f"| {model} | {resources['elapsed_seconds'] / 60:.2f} | {' | '.join(memory)} |")
    scores = test["overall"]
    counts = test["fixed_threshold"]["0.25"]
    lines.extend([
        "", "GPU numbers are PyTorch allocator peaks during training. Reserved memory includes its allocator cache.",
        "",
    ])
    for model, run in runs.items():
        weights = projectRoot / run["checkpoint"]
        artifacts = {"curves": weights.parent.parent / "results.png",
                     "epoch metrics": weights.parent.parent / "results.csv",
                     "confusion matrix": weights.parent.parent / "confusion_matrix.png",
                     "best weights": weights}
        links = [f"[{label}](<{Path(os.path.relpath(path, report)).as_posix()}>)"
                 for label, path in artifacts.items() if path.is_file()]
        lines.append(f"- **{model}** " + " · ".join(links))
    lines.extend([
        "", "## Final held-out test", "",
        f"{selected} scored **{percent(scores['map50'])} mAP@50** and "
        f"**{percent(scores['map50_95'])} mAP@50–95**, with precision {percent(scores['precision'])} "
        f"and recall {percent(scores['recall'])}. At confidence 0.25 it had "
        f"{counts['tp']} correct detections, {counts['fp']} false positives, and {counts['fn']} missed defects.",
        "", "[Selection record](selection.json) · [A1 validation](a1-val/evaluation.json) · "
        "[A2 validation](a2-val/evaluation.json) · [Final test metrics](selected-test/evaluation.json) · "
        "[Per-class test results](selected-test/per_class.csv) · [Test counts by size](selected-test/detection-counts.json)", "",
    ])
    (report / "report.md").write_text("\n".join(lines), encoding="utf-8")


# Compare the runs on validation before opening the held-out test split.
def compare(dataset, runPaths, report, device):
    verifyFrozen(dataset)
    runs = trainingRuns(dataset, runPaths)
    report.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(report / ".ultralytics"))
    valYaml = dataset / "data.yaml"
    batch = runs["A1"]["training"]["batch"]
    weights = {model: path / "weights" / "best.pt" for model, path in runPaths.items()}
    validation = {
        model: score(valYaml, weights[model], "val", size, batch, device, report / (model.lower() + "-val"))
        for model, size in sizes.items()
    }
    selected = chooseModel(validation)
    decision = {
        "model": selected, "image_size": sizes[selected], "checkpoint_sha256": runs[selected]["checkpoint_sha256"],
        "freeze_sha256": sha256File(dataset / "freeze.json"), "basis": "validation only",
        "selection_rule": "highest mAP@50–95, then highest mAP@50, then lower resolution",
        "validation": {key: value["overall"] for key, value in validation.items()},
    }
    lock = report / "selection.json"
    previous = loadJson(lock)
    if previous is not None and previous != decision:
        raise DatasetError("The validation decision differs from the locked selection. Use a new comparison folder.")
    if previous is None:
        saveJson(lock, decision)
    crossSize = {}
    if selected == "A2":
        for model, other in (("A1", "A2"), ("A2", "A1")):
            crossSize[model] = score(valYaml, weights[model], "val", sizes[other], batch, device,
                                     report / (model.lower() + "-alternate-val"))
    test = score(dataset / "evaluation.yaml", weights[selected], "test", sizes[selected], batch, device,
                 report / "selected-test")
    verifyFrozen(dataset)
    saveJson(report / "comparison.json", {"runs": runs, "validation": validation, "selection": decision,
                                          "alternate_inference": crossSize, "final_test": test})
    writeComparison(report, runs, validation, selected, test, crossSize)
    print(f"Selected {selected} on validation. Comparison: {report / 'report.md'}")



# Greedily match confidence-sorted detections to the best remaining label.
def taxonomyMatches(overlap, predicted, actual, iou, classAware=True):
    available = np.ones(len(actual), dtype=bool)
    matches = {}
    for index, label in enumerate(predicted):
        valid = available & (label == actual) if classAware else available
        candidates = np.flatnonzero(valid & (overlap[:, index] >= iou))
        if candidates.size:
            chosen = int(candidates[np.argmax(overlap[candidates, index])])
            matches[index] = chosen
            available[chosen] = False
    return matches


# Apply identical five-class suppression and score one checkpoint on the mapped validation labels.
def scoreTaxonomy(datasetPath, weights, sourceNames, mapping, names, device, output):
    import torch
    from torchvision.ops import batched_nms
    from ultralytics import YOLO
    from ultralytics.utils.metrics import ConfusionMatrix, ap_per_class, box_iou

    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output.parent / ".ultralytics"))
    model = YOLO(str(weights))
    if model.task != "detect" or model.names != dict(enumerate(sourceNames)) or len(mapping) != len(sourceNames):
        raise DatasetError(f"Unexpected detection classes in {weights}.")
    deviceId = pickDevice(device)
    dataset, images, _ = evalData(datasetPath, "val")
    if tuple(dataset.names.values()) != names:
        raise DatasetError("Validation class IDs do not match the remapped predictions.")
    confusion = ConfusionMatrix(names=dict(enumerate(names)), task="detect")
    thresholdsIou = np.linspace(0.50, 0.95, 10)
    totals = {str(c): Counter(tp=0, fp=0, fn=0, localized=0, localized_at_30=0, wrong_class=0,
                              physical_targets=0, physical_correct=0, physical_localized=0) for c in thresholds}
    annotationId = names.index("annotations")
    bySize = {str(c): {label: Counter(total=0, correct=0, localized=0) for label in sizeLabels} for c in thresholds}
    records = []
    classStats = []
    locationStats = []
    suppression = Counter(native=0, after_remap_nms=0, evaluated=0)
    for path in images:
        image = openPhoto(path)
        h, w = image.shape[:2]
        rows = labelFor(path, dataset.yamlPath.parent).read_text(encoding="utf-8").splitlines()
        targets = [parseBox(row, dataset.names) for row in rows if row.strip()]
        rectangles = np.asarray([box.xyxy for box in targets], dtype=np.float32).reshape(-1, 4) * [w, h, w, h]
        gt = np.array([box.classId for box in targets], dtype=int)
        shortSide = np.minimum(rectangles[:, 2] - rectangles[:, 0], rectangles[:, 3] - rectangles[:, 1]) * 640 / max(w, h)
        bins = np.digitize(shortSide, (8, 16, 32))

        result = model.predict(image, imgsz=640, conf=0.001, iou=0.70, max_det=3000, rect=False,
                               device=deviceId, verbose=False)[0]
        xy = result.boxes.xyxy.cpu()
        conf = result.boxes.conf.cpu()
        remapped = torch.as_tensor(mapping)[result.boxes.cls.cpu().long()]
        surviving = batched_nms(xy, conf, remapped, 0.70)
        ranked = surviving[:300]
        suppression.update(native=len(xy), after_remap_nms=len(surviving), evaluated=len(ranked))
        # Run an additional localization-only AP pass after suppressing across all damage classes.
        agnosticRanked = batched_nms(xy, conf, torch.zeros_like(remapped), 0.70)[:300]
        gtBoxes = torch.tensor(rectangles, dtype=torch.float32)
        overlap = box_iou(gtBoxes, xy[ranked]).numpy()
        pred = remapped[ranked].numpy()
        confidence = conf[ranked].numpy()
        byIou = np.zeros((len(pred), len(thresholdsIou)), dtype=bool)
        agnosticPred = np.zeros(len(agnosticRanked), dtype=int)
        agnosticGt = np.zeros(len(gt), dtype=int)
        agnosticOverlap = box_iou(gtBoxes, xy[agnosticRanked]).numpy()
        byAgnosticIou = np.zeros((len(agnosticPred), len(thresholdsIou)), dtype=bool)
        for j, iou in enumerate(thresholdsIou):
            typed = taxonomyMatches(overlap, pred, gt, iou)
            loc = taxonomyMatches(agnosticOverlap, agnosticPred, agnosticGt, iou, classAware=False)
            byIou[list(typed), j] = True
            byAgnosticIou[list(loc), j] = True
        classStats.append((byIou, confidence, pred, gt))
        locationStats.append((byAgnosticIou, conf[agnosticRanked].numpy(), agnosticPred, agnosticGt))
        frame = {"image": path.name, "cutoffs": {}}
        for cutoff in thresholds:
            key = str(cutoff)
            active = np.flatnonzero(confidence >= cutoff)
            activePred = pred[active]
            cutOverlap = overlap[:, active]
            typed = taxonomyMatches(cutOverlap, activePred, gt, 0.50)
            located = taxonomyMatches(cutOverlap, activePred, gt, 0.50, classAware=False)
            loose = taxonomyMatches(cutOverlap, activePred, gt, 0.30, classAware=False)
            wrong = sum(int(activePred[i] != gt[j]) for i, j in located.items())
            counts = Counter(tp=len(typed), fp=len(activePred) - len(typed), fn=len(gt) - len(typed),
                             localized=len(located), localized_at_30=len(loose), wrong_class=wrong,
                             physical_targets=int(np.count_nonzero(gt != annotationId)),
                             physical_correct=sum(int(gt[j] != annotationId) for j in typed.values()),
                             physical_localized=sum(int(gt[j] != annotationId) for j in located.values()))
            totals[key].update(counts)
            frame["cutoffs"][key] = dict(counts)
            matchedTargets = set(typed.values())
            locatedTargets = set(located.values())
            for i, b in enumerate(bins):
                bySize[key][sizeLabels[b]].update(total=1, correct=int(i in matchedTargets),
                                                   localized=int(i in locatedTargets))
            if cutoff == 0.25:
                for i, j in located.items():
                    confusion.matrix[activePred[i], gt[j]] += 1
                for i in set(range(len(activePred))) - set(located):
                    confusion.matrix[activePred[i], len(names)] += 1
                for j in set(range(len(gt))) - locatedTargets:
                    confusion.matrix[len(names), gt[j]] += 1
                indices = ranked[active.tolist()]
                frame["targets"] = [{"class": int(cid), "xyxy": box.tolist()} for cid, box in zip(gt, rectangles)]
                frame["predictions"] = [{"class": int(cid), "xyxy": box, "score": float(prob)}
                                        for cid, box, prob in zip(activePred, xy[indices].tolist(), confidence[active])]
        records.append(frame)
    confusion.plot(normalize=False, save_dir=output)
    confusion.plot(normalize=True, save_dir=output)
    _, _, precision, recall, _, ap, ids, *_ = ap_per_class(
        *(np.concatenate(group) for group in zip(*classStats)), names=dict(enumerate(names)), plot=True, save_dir=output,
    )
    _, _, _, _, _, locAp, *_ = ap_per_class(*(np.concatenate(group) for group in zip(*locationStats)))
    summaries = {}
    for key, counts in totals.items():
        targets = counts["tp"] + counts["fn"]
        physical = counts["physical_targets"]
        summaries[key] = {**metrics(counts), "fp_per_image": counts["fp"] / len(images),
                          "localization_recall": counts["localized"] / targets,
                          "localization_recall_at_30": counts["localized_at_30"] / targets,
                          "physical_localization_recall": counts["physical_localized"] / physical if physical else None}
    summary = {"weights_sha256": sha256File(weights), "dataset_yaml_sha256": sha256File(datasetPath),
               "images": len(images), "ground_truth_boxes": int(sum(len(args[3]) for args in classStats)),
               "overall": {"map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()), "precision": float(precision.mean()),
                           "recall": float(recall.mean()), "one_class_ap50": float(locAp[:, 0].mean())},
               "per_class": {names[int(cid)]: {"map50": float(ap[i, 0]), "map50_95": float(ap[i].mean()),
                                               "precision": float(precision[i]), "recall": float(recall[i])}
                             for i, cid in enumerate(ids)},
               "thresholds": summaries, "size_bins": bySize, "suppression_counts": dict(suppression), "frames": records}
    saveJson(output / "evaluation.json", summary)
    return summary


# Show ground truth and both predictions on the same full-size validation photographs.
def drawTaxonomyExamples(datasetPath, old, new, names, output, *, titles=None, cutoff=0.25, showFalseAlarms=False):
    from PIL import Image, ImageDraw, ImageFont

    _, photos, _ = evalData(datasetPath, "val")
    paths = {p.name: p for p in photos}
    comparable = list(zip(old["frames"], new["frames"]))
    # Include focused examples and a missed-defect example.
    selected = []
    key = str(cutoff)
    for best in (lambda pair: pair[0]["cutoffs"][key]["tp"], lambda pair: pair[1]["cutoffs"][key]["tp"],
                 lambda pair: sum(p["cutoffs"][key]["fn"] for p in pair)):
        _, pair = max(((best(p), p) for p in comparable if p not in selected), key=lambda item: item[0])
        selected.append(pair)
    if showFalseAlarms:
        clean = [pair for pair in comparable if pair not in selected and not pair[0]["targets"]]
        if clean:
            selected.append(max(clean, key=lambda pair: sum(p["cutoffs"][key]["fp"] for p in pair)))

    panelW, panelH = 410, 270
    canvas = Image.new("RGB", (panelW * 3, 32 + len(selected) * (panelH + 40)), "#f0f4f8")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=17)
    detail = ImageFont.load_default(size=13)
    headings = titles or ("Ground truth", "Eight-class predictions remapped", "Five-class predictions")
    for i, name in enumerate(headings):
        draw.text((panelW * i + 12, 6), name, font=title, fill="#162d42")
    palette = ("#f888f0", "#82ffbf", "#77def9", "#ffee86", "#ffae80")
    for row, (before, after) in enumerate(selected):
        with Image.open(paths[before["image"]]) as original:
            width, height = original.size
            preview = original.convert("RGB")
        preview.thumbnail((panelW - 16, panelH), Image.Resampling.LANCZOS)
        scaleX, scaleY = preview.width / width, preview.height / height
        y = 34 + row * (panelH + 40)
        draw.text((12, y), before["image"], font=detail, fill="#162d42")
        predictions = (before["predictions"], after["predictions"])
        if cutoff != 0.25:
            predictions = tuple([{"class": 0, "xyxy": p["xyxy"], "score": p["confidence"]}
                                 for p in frame["scored"] if p["confidence"] >= cutoff] for frame in (before, after))
        for col, regions in enumerate((before["targets"], *predictions)):
            x = col * panelW + 8
            canvas.paste(preview, (x, y + 20))
            for r in regions:
                left, top, right, bottom = r["xyxy"]
                bounds = (x + left * scaleX, y + 20 + top * scaleY, x + right * scaleX, y + 20 + bottom * scaleY)
                color = palette[r["class"]]
                draw.rectangle(bounds, outline=color, width=2)
                if len(names) == 1:
                    if "score" in r:
                        scoreText = f"{r['score']:.3f}"
                        textX = min(bounds[0], x + preview.width - draw.textlength(scoreText, font=detail))
                        draw.text((textX, max(y + 20, bounds[1] - 13)), scoreText, fill=color, font=detail,
                                  stroke_width=2, stroke_fill="black")
                    continue
                label = names[r["class"]]
                if "score" in r:
                    label += f" {r['score']:.2f}"
                draw.text((bounds[0], max(y + 20, bounds[1] - 13)), label, fill=color, font=detail,
                          stroke_width=2, stroke_fill="black")
    canvas.save(output, quality=92)


# Read the two training output folders and the frozen curated dataset.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=projectRoot / "datasets/processed/baseline_curated_v1")
    parser.add_argument("--a1", type=Path, default=projectRoot / "models/baseline/curated-a1-640/baseline")
    parser.add_argument("--a2", type=Path, default=projectRoot / "models/baseline/curated-a2-960/baseline")
    parser.add_argument("--output-dir", type=Path, default=projectRoot / "outputs/reports/curated-a1-a2/comparison")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        compare(args.dataset.resolve(), {"A1": args.a1.resolve(), "A2": args.a2.resolve()},
                args.output_dir.resolve(), args.device)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

