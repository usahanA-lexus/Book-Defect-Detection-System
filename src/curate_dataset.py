"""Prepare a curated review queue or audit and freeze its approved dataset."""

# Functions in this file
# - fingerprint(), captureDistance(), inspectBoxes(), screenDuplicates(), choosePhotos()
# - knownOutlines(), curate(), auditReview(), writeAudit(), verifyReviewedExport()
# - auditAndFreeze(), prepareMain(), freezeMain(), main()

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

from src.annotation_review import classes, freeze, loadJson, saveJson, splits, verifyFrozen
from src.book_region import acceptsPrediction, boxPolygon, findBook, fullFrameBoundary
from src.dataset_format import DatasetError, resolveInside, sha256File
from src.dataset_inspection import Box, parseBox
from src.dataset_utils import projectRoot
from src.preprocess import yoloRow
from src.review_geometry import alignExports, boxOverlap, imageFeatures, rotateBox


targets = {"train": 100, "val": 30, "test": 30}

# Keep recognizable titles and their adjacent, visually similar views in one split.
# These conservative groups do not claim that the source provides physical book IDs.
possibleSameBooks = {
    "1001 Ways to Reward Employees": ("3193", "3194"),
    "Brave New World": ("20240201_192431", "20240201_192918", "20240201_192932"),
    "A Dance with Dragons": ("20240201_193240", "20240201_193245", "20240201_193249"),
    "A Clash of Kings": ("20240201_193346", "20240201_193349", "20240201_193416"),
    "Koko": ("20240201_194452", "20240201_194501", "20240201_194513"),
    "Marked pages from the 19:57–19:58 capture sequence": (
        "20240201_195703", "20240201_195712", "20240201_195736", "20240201_195804", "20240201_195815"
    ),
    "The Rise of Kyoshi": ("20240201_195639", "20240201_195904"),
    "Under the Covers and Between the Sheets": ("20240201_200413", "20240201_200416"),
    "The Purpose Driven Life": ("20240201_200124", "20240201_200137", "20240201_200159"),
    "Candid Moments": ("20240201_201311", "20240201_201320", "20240201_201326"),
    "The Money Is the Gravy": ("20240201_201335", "20240201_201341", "20240201_201344"),
    "It's Not How Good You Are": (
        "20240201_201719", "20240201_201722", "20240201_201728", "20240201_201742", "20240201_201815", "20240201_201546"
    ),
    "Painless Evidence-Based Medicine": ("20240202_154613", "20240202_154627", "20240202_154634"),
    "Today's the Day": ("20240202_155156", "20240202_155225"),
    "Veronika Decides to Die": ("20240202_155542", "20240202_155551", "20240202_155602"),
    "The Red Pyramid": ("20240202_155825", "20240202_155831", "20240202_155839"),
    "The Road Unseen": ("20240202_160349", "20240202_160404", "20240202_160408"),
    "Open pages from the 16:14 capture sequence": ("20240202_161432", "20240202_161442", "20240202_161450", "20240202_161457"),
    "The Son of Neptune": ("20240202_161515", "20240202_161525", "20240202_161527"),
    "Crisis in the Pacific": ("20240202_164010", "20240202_164032", "20240202_164036"),
    "Writing a Great Movie": ("20240202_164207", "20240202_165142"),
    "Vegetarian cookbook": ("3126", "3127", "3130", "3131", "3132"),
    "Textbook views from the 3160–3164 capture sequence": ("3160", "3164"),
}


# Record rotation-aware perceptual hashes, color composition, and image sharpness.
def fingerprint(path):
    with Image.open(path) as photo:
        photo = photo.convert("RGB")
        photo.thumbnail((480, 480), Image.Resampling.LANCZOS)
    thumb = np.asarray(photo)
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    square = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    hashes = []
    for turns in range(4):
        features = cv2.dct(np.ascontiguousarray(np.rot90(square, turns)))[:8, :8].flatten()[1:]
        hashes.append(int("".join(str(int(v > np.median(features))) for v in features), 2))
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [9, 3], [0, 180, 0, 256]).flatten()
    colors = np.sqrt(hist / hist.sum())
    light = cv2.calcHist([gray], [0], None, [8], [0, 256]).flatten()
    composition = np.r_[0.7 * colors, 0.3 * np.sqrt(light / light.sum())]
    return hashes, composition, float(cv2.Laplacian(gray, cv2.CV_64F).var()), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)


# Lower the selection preference for adjacent captures that might show the same book.
def captureDistance(first, second):
    pattern = r"IMG_(?:(\d{8})_)?(\d+)_jpg"
    firstMatch = re.fullmatch(pattern, first)
    secondMatch = re.fullmatch(pattern, second)
    if firstMatch is None or secondMatch is None or firstMatch[1] != secondMatch[1]:
        return 1
    a, b = int(firstMatch[2]), int(secondMatch[2])
    if firstMatch[1]:
        a, b = (n // 10000 * 3600 + n // 100 % 100 * 60 + n % 100 for n in (a, b))
        return min(1, abs(a - b) / 45)
    return min(1, abs(a - b) / 6)


# Repair exact duplicates and precision clipping, and flag geometry needing human judgment.
def inspectBoxes(boxes, image, confirmed, photoSize):
    cleaned, issues, repairs = [], [], []
    seen = set()
    w, h = photoSize
    for index, box in enumerate(boxes, 1):
        cid, bounds = box["classId"], box["xyxy"]
        if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds) or not 0 <= cid < len(classes):
            issues.append(f"Box {index} has invalid coordinates or class. Redraw if the defect is visible.")
            continue
        a, b, c, d = bounds
        if min(bounds) < -1e-5 or max(bounds) > 1 + 1e-5 or c <= a or d <= b:
            issues.append(f"Box {index} has invalid geometry. Redraw if the defect is visible.")
            continue
        clipped = tuple(float(v) for v in np.clip(bounds, 0, 1))
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            issues.append(f"Box {index} has no visible area. Redraw if the defect is visible.")
            continue
        key = (cid, clipped)
        if key in seen:
            repairs.append(f"Removed exact duplicate box {index}.")
            continue
        seen.add(key)
        if clipped != tuple(bounds):
            repairs.append(f"Clipped only the rounding overflow on box {index}.")
        if min((c - a) * w, (d - b) * h) * 640 / max(w, h) < 4:
            issues.append(f"Box {index} is under 4 px on its shorter side at 640 px.")
        if any(x["classId"] == cid and boxOverlap(clipped, x["xyxy"]) >= 0.90 for x in cleaned):
            issues.append(f"Box {index} nearly duplicates another {classes[cid]} box.")
        cleaned.append({"classId": cid, "xyxy": list(clipped)})

    vh, vw = image.shape[:2]
    outline = confirmed if confirmed is not None else findBook(image)
    if outline is not None and cleaned:
        book, padded = fullFrameBoundary(image.shape, outline)
        outside = [
            i for i, box in enumerate(cleaned, 1)
            if not acceptsPrediction(boxPolygon(np.asarray(box["xyxy"]) * [vw, vh, vw, vh]), book, padded)
        ]
        area = cv2.contourArea(book) / (vw * vh)
        # Unconfirmed contours can be printed text or an inner panel, so treat them as clues.
        if outside and (confirmed is not None or (0.30 <= area <= 0.91 and len(outside) * 3 <= len(cleaned))):
            kind = "confirmed" if confirmed is not None else "suggested"
            issues.append(f"Check boxes {', '.join(map(str, outside))} outside the {kind} book outline.")
    return cleaned, issues, repairs


# Keep one exact or feature-verified source and quarantine unresolved close cross-split candidates.
def screenDuplicates(rows):
    shapeMatches = []
    candidates = []
    excluded = set()
    features = {}
    detector = cv2.SIFT.create(nfeatures=650)
    pathsById = {r["id"]: r for r in rows}
    preferred = {"test": 0, "val": 1, "train": 2}
    for a, b in combinations(rows, 2):
        exact = bool(a["digests"] & b["digests"])
        distance = min((a["hashes"][0] ^ v).bit_count() for v in b["hashes"])
        if not exact and distance > 7:
            continue
        geometry = None
        if not exact:
            for row in (a, b):
                if row["id"] not in features:
                    features[row["id"]] = imageFeatures(row["path"], detector)
            geometry = alignExports(features[a["id"]], features[b["id"]])
        if exact or geometry is not None:
            kept = min((a, b), key=lambda c: (preferred[c["split"]], c["tier"], c["id"]))
            other = b if kept is a else a
            excluded.add(other["id"])
            shapeMatches.append({"kept": kept["id"], "removed": other["id"], "exact": exact, "distance": distance})
        elif a["split"] != b["split"]:
            excluded.update((a["id"], b["id"]))
            candidates.append({"ids": [a["id"], b["id"]], "distance": distance})
    known = []
    for title, codes in possibleSameBooks.items():
        names = {f"IMG_{code}_jpg" for code in codes}
        book = [row for row in pathsById.values() if row["source"] in names]
        if len({r["split"] for r in book}) > 1:
            keep = min(book, key=lambda c: preferred[c["split"]])["split"]
            removed = [r["id"] for r in book if r["split"] != keep]
            excluded.update(removed)
            known.append({"title": title, "sources": sorted(names), "retainedSplit": keep, "excluded": removed})
    return excluded, {"verifiedPhotoMatches": shapeMatches, "unresolvedCrossSplitHashCandidates": candidates,
                      "possibleSharedBookTitles": known}


# Keep approved photos where possible and choose the rest for class support and visual variety.
def choosePhotos(rows, target, floor, usedBooks):
    selected = []
    counts = Counter()
    present = set()
    def add(row):
        selected.append(row)
        present.add(row["id"])
        counts.update(row["classIds"])
        if row["book"]:
            usedBooks.add(row["book"])
    known = {row["book"] for row in rows if row["book"] and row["book"] in usedBooks}
    rows = [row for row in rows if row["book"] not in known]
    for row in sorted(rows, key=lambda row: (row["tier"], row["id"])):
        if row["tier"] == 0 and len(selected) < target and (not row["book"] or row["book"] not in usedBooks):
            add(row)
    availability = Counter(cid for row in rows for cid in row["classIds"])
    while len(selected) < target:
        eligible = [r for r in rows if r["id"] not in present and (not r["book"] or r["book"] not in usedBooks)]
        if not eligible:
            raise DatasetError("Too few candidate photos after the overlap checks.")
        def preference(row):
            coverage = sum(
                max(0, floor - counts[cid]) / floor * (1 + (floor * 2) / max(floor, availability[cid]))
                for cid in row["classIds"]
            )
            diversity = min((float(np.linalg.norm(row["appearance"] - e["appearance"])) for e in selected), default=1)
            nearby = min((captureDistance(row["source"], e["source"]) for e in selected), default=1)
            return (2.8 * coverage + 0.9 * diversity + 0.7 * nearby + 0.12 * math.log1p(row["sharpness"])
                    - 1.2 * (row["tier"] == 2) + 0.15 * bool(row["classIds"]), -row["id"])
        add(max(eligible, key=preference))
    return selected


# Reuse only manually confirmed book outlines on the exact reviewed photo and orientation.
def knownOutlines():
    root = projectRoot / "outputs/reports"
    val = loadJson(root / "book-filter-validation-pilot/boundaries.json", {})
    train = loadJson(root / "book-localization/pilot-corners.json", {})
    return val, train


# Save a separate curated review manifest, queue, audit, and any reused approvals.
def curate(work, output):
    if output.exists():
        raise DatasetError("Choose a new directory for the curated review.")
    manifest = loadJson(work / "manifest.json")
    if manifest is None:
        raise DatasetError("Prepare the source review before curating it.")
    source = Path(manifest["source"]).parent
    reviews = loadJson(work / "reviews.json", {})
    valOutlines, trainOutlines = knownOutlines()
    titleGroups = {f"IMG_{code}_jpg": title for title, codes in possibleSameBooks.items() for code in codes}
    rows = []
    cv2.setNumThreads(2)
    for e in manifest["entries"]:
        key = str(e["id"])
        record = reviews.get(key, {})
        saved = record.get("targetSplit", e["split"]) == e["split"] and bool(record)
        index = record["variant"] if saved else 0
        variant = e["variants"][index]
        turns = record["turns"] if saved else variant["turns"]
        extent = (variant["height"], variant["width"]) if turns % 2 else (variant["width"], variant["height"])
        path = resolveInside(source, source, variant["path"])
        hashes, appearance, sharpness, photo = fingerprint(path)
        photo = np.ascontiguousarray(np.rot90(photo, -turns))
        vh, vw = photo.shape[:2]
        signature = {"imageSha256": variant["sha256"], "turns": turns, "revision": record.get("revision")}
        val, train = valOutlines.get(key, {}), trainOutlines.get(key, {})
        confirmed = None
        if val.get("signature") == signature and val.get("corners") is not None:
            scale = [(vw - 1) / (extent[0] - 1), (vh - 1) / (extent[1] - 1)]
            confirmed = np.asarray(val["corners"], dtype=np.float32) * scale
        elif (train.get("image_sha256"), train.get("turns"), train.get("revision")) == (
            variant["sha256"], turns, record.get("revision")
        ):
            confirmed = np.asarray(train["corners"], dtype=np.float32) * [vw - 1, vh - 1]
        initial = record["boxes"] if saved else [rotateBox(box, turns) for box in variant["boxes"]]
        boxes, issues, repairs = inspectBoxes(initial, photo, confirmed, extent)
        approved = saved and record["status"] == "approved"
        if not approved:
            issues.extend(reason for reason in e["reasons"]
                          if "mismatch" in reason or "disagree" in reason or "orientation" in reason)
        if saved and record["status"] == "flagged":
            issues.append(record["note"])
        tier = 2 if issues else 0 if approved else 1
        bookId = record.get("bookId", "").strip().casefold()
        titleGroup = titleGroups.get(e["source"], "")
        rows.append({
            "id": e["id"], "split": e["split"], "source": e["source"], "entry": e,
            "record": record if saved else {}, "book": bookId or titleGroup, "verifiedBook": bookId,
            "variant": index, "turns": turns, "boxes": boxes, "issues": issues, "repairs": repairs, "tier": tier,
            "classIds": {box["classId"] for box in boxes}, "digests": {v["sha256"] for v in e["variants"]},
            "path": path, "hashes": hashes, "appearance": appearance, "sharpness": sharpness,
        })
    excluded, overlap = screenDuplicates(rows)
    selected = {}
    books = set()
    for split in ("test", "val", "train"):
        candidates = [r for r in rows if r["split"] == split and r["id"] not in excluded]
        selected[split] = choosePhotos(candidates, targets[split], 10 if split == "train" else 4, books)
    output.mkdir(parents=True)
    kept, decisions, inventory, batches = [], {}, {}, []
    classCounts = {s: {name: {"photos": 0, "boxes": 0} for name in classes} for s in splits}
    totals = {}
    tiers = ("already approved", "quick approval", "inspect flags")
    for split in splits:
        chosen = sorted(selected[split], key=lambda row: (row["tier"] != 2, row["tier"], row["id"]))
        totals[split] = dict(Counter(tiers[r["tier"]] for r in chosen))
        count = math.ceil(len(chosen) / 30)
        for i in range(count):
            chunk = chosen[i * len(chosen) // count:(i + 1) * len(chosen) // count]
            batches.append({"name": f"{split}-{i + 1:02}", "photos": [row["id"] for row in chunk]})
        for row in chosen:
            e = row["entry"] | {"reviewTier": tiers[row["tier"]], "reasons": row["issues"],
                                "priority": 50 if row["issues"] else 0}
            kept.append(e)
            fields = row["record"]
            if fields or row["repairs"] or row["issues"]:
                decisions[str(row["id"])] = {
                    **fields, "variant": row["variant"], "turns": row["turns"], "boxes": row["boxes"],
                    "revision": fields.get("revision", 0), "status": "approved" if row["tier"] == 0 else "draft",
                    "targetSplit": split, "reviewer": fields.get("reviewer", ""), "bookId": fields.get("bookId", ""),
                    "note": fields.get("note", ""),
                }
            for cid in row["classIds"]:
                classCounts[split][classes[cid]]["photos"] += 1
            for box in row["boxes"]:
                classCounts[split][classes[box["classId"]]]["boxes"] += 1
            inventory[str(row["id"])] = {
                "split": split, "source": row["source"], "startingExport": e["variants"][row["variant"]]["path"],
                "titleGroup": titleGroups.get(row["source"]),
                "tier": tiers[row["tier"]], "reasons": row["issues"], "repairs": row["repairs"],
            }
    saveJson(output / "manifest.json", manifest | {"entries": kept, "batches": batches, "preserveSplits": True})
    saveJson(output / "reviews.json", decisions)
    saveJson(output / "curation.json", {
        "selected": targets, "reviewTiers": totals, "classes": classCounts, "overlap": overlap,
        "verifiedBookIds": len({r["verifiedBook"] for group in selected.values() for r in group if r["verifiedBook"]}),
        "selectedTitleGroups": len({v["titleGroup"] for v in inventory.values() if v["titleGroup"]}),
        "photos": inventory,
    })
    print(f"Prepared {len(kept)} source photos in {output}")
    print(totals)


# Check saved approvals, box geometry, source identity, and known book groups.
def auditReview(work):
    manifest = loadJson(work / "manifest.json")
    if manifest is None or manifest["classes"] != classes:
        raise DatasetError("The curated review must use the project’s eight classes.")
    entries = manifest["entries"]
    reviewBytes = (work / "reviews.json").read_bytes()
    reviews = json.loads(reviewBytes)
    pending = Counter(e["split"] for e in entries if reviews.get(str(e["id"]), {}).get("status") != "approved")
    if pending:
        raise DatasetError(f"Photographs still need approval: {dict(pending)}")
    if Counter(e["split"] for e in entries) != targets:
        raise DatasetError(f"Expected the planned curated split sizes: {targets}")
    if len({e["source"] for e in entries}) != len(entries):
        raise DatasetError("A source photograph occurs more than once in the curated review.")

    source = Path(manifest["source"]).parent
    names = dict(enumerate(classes))
    titleBySource = {f"IMG_{code}_jpg": title for title, codes in possibleSameBooks.items() for code in codes}
    books = defaultdict(set)
    titles = defaultdict(set)
    rows = []
    issues = []
    stats = {
        split: {"images": 0, "negative_images": 0, "boxes": 0, "short_side_under_8px": 0,
                "classes": {name: {"images": 0, "boxes": 0} for name in classes}}
        for split in targets
    }
    cv2.setNumThreads(2)
    for entry in entries:
        split = entry["split"]
        review = reviews[str(entry["id"])]
        if review["targetSplit"] != split:
            raise DatasetError(f"Keep {entry['source']} in its original split.")
        variant = entry["variants"][review["variant"]]
        path = resolveInside(source, source, variant["path"])
        if sha256File(path) != variant["sha256"]:
            raise DatasetError(f"Source photo changed: {entry['source']}")
        rows.append({
            "id": entry["id"], "source": entry["source"], "split": split, "tier": 0,
            "hashes": fingerprint(path)[0], "path": path, "digests": {v["sha256"] for v in entry["variants"]},
        })

        if review["bookId"].strip():
            books[review["bookId"].strip().casefold()].add(split)
        if entry["source"] in titleBySource:
            titles[titleBySource[entry["source"]]].add(split)
        summary = stats[split]
        summary["images"] += 1
        summary["negative_images"] += int(not review["boxes"])
        w, h = variant["width"], variant["height"]
        if review["turns"] % 2:
            w, h = h, w
        seenRows, present = set(), set()
        for index, record in enumerate(review["boxes"], 1):
            try:
                row = yoloRow(Box(record["classId"], tuple(record["xyxy"])))
                box = parseBox(row, names)
                if row in seenRows:
                    raise ValueError("Repeated box with identical coordinates and class.")
            except (ValueError, TypeError, KeyError) as error:
                issues.append({"source": entry["source"], "box": index, "problem": str(error)})
                continue
            seenRows.add(row)
            name = names[box.classId]
            present.add(name)
            summary["boxes"] += 1
            summary["classes"][name]["boxes"] += 1
            a, b, c, d = box.xyxy
            summary["short_side_under_8px"] += int(min((c-a)*w, (d-b)*h) * 640 / max(w, h) < 8)
        for name in present:
            summary["classes"][name]["images"] += 1

    excluded, overlap = screenDuplicates(rows)
    return {
        "dataset_version": "baseline_curated_v1",
        "review_sha256": sha256(reviewBytes).hexdigest(),
        "splits": stats,
        "invalid_annotations": issues,
        "overlap": overlap,
        "excluded_photo_ids": sorted(excluded),
        "book_id_conflicts": {book: sorted(found) for book, found in books.items() if len(found) > 1},
        "known_title_conflicts": {title: sorted(found) for title, found in titles.items() if len(found) > 1},
        "identified_book_ids": len(books), "identified_title_groups": len(titles),
    }


# Write the final counts and describe the split and label checks.
def writeAudit(report, audit, output):
    stats = audit["splits"]
    lines = [
        "# Curated dataset audit",
        "",
        f"Dataset version **{audit['dataset_version']}**. "
        f"Audited {sum(s['images'] for s in stats.values())} individually approved source photos.",
        "",
        "| Split | Images | Boxes | Approved clean images | Boxes under 8 px at 640 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {split} | {s['images']} | {s['boxes']} | {s['negative_images']} | {s['short_side_under_8px']} |"
        for split, s in stats.items()
    )
    lines.extend(["", "Class counts are positive photos / boxes.", "",
                  "| Class | Train | Validation | Test |", "| --- | ---: | ---: | ---: |"])
    for name in classes:
        cells = [f"{s['classes'][name]['images']} / {s['classes'][name]['boxes']}" for s in stats.values()]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines.extend([
        "", f"The audit found **{len(audit['invalid_annotations'])} invalid or duplicate annotation rows**.", "",
        "Checked the source photo names, SHA-256 for all available variants, and rotation-aware perceptual similarity. "
        "Feature alignment checked close hash candidates. No photo overlap crossed splits. "
        f"The reviewed selection covers {audit['identified_title_groups']} documented title or capture groups "
        f"and has {audit['identified_book_ids']} reviewer-entered book identifiers. "
        "No identifiable group crossed splits. Physical-copy identity is unknown for other views.",
        "",
        f"The verified freeze is at {output.as_posix()}. "
        "It records the image, label, and YAML hashes. The test files are under the separate heldout directory.",
        "", "[Machine-readable audit](dataset-audit.json)", "",
    ])
    (report / "dataset-audit.md").write_text("\n".join(lines), encoding="utf-8")


# Check that the hashed export contains the same labels and photo selections we audited.
def verifyReviewedExport(work, output, audit):
    if sha256File(work / "reviews.json") != audit["review_sha256"]:
        raise DatasetError("A saved review changed during the audit. Run the audit again.")
    frozen = loadJson(output / "freeze.json")
    manifest = loadJson(work / "manifest.json")
    reviews = loadJson(work / "reviews.json")
    if frozen is None or manifest is None or reviews is None:
        raise DatasetError("The freeze record or saved review files are missing.")
    records = {item["source"]: item for item in frozen["files"]}
    if set(records) != {entry["source"] for entry in manifest["entries"]}:
        raise DatasetError("Frozen photo identities differ from the approved selection.")
    for entry in manifest["entries"]:
        review = reviews[str(entry["id"])]
        record = records[entry["source"]]
        expected = "".join(
            yoloRow(Box(box["classId"], tuple(box["xyxy"]))) + "\n" for box in review["boxes"]
        )
        selected = entry["variants"][review["variant"]]["path"]
        if (record["split"] != review["targetSplit"] or record["sourceExport"] != selected
                or (output / record["label"]).read_text(encoding="utf-8") != expected):
            raise DatasetError(f"Frozen photo or labels differ from the review: {entry['source']}")


# Validate the approved selection, freeze it, and verify the resulting file hashes.
def auditAndFreeze(work, output, report):
    audit = auditReview(work)
    report.mkdir(parents=True, exist_ok=True)
    saveJson(report / "dataset-audit.json", audit)
    if any(audit[key] for key in ("invalid_annotations", "excluded_photo_ids", "book_id_conflicts", "known_title_conflicts")):
        raise DatasetError(f"Resolve the annotation or overlap findings in {report / 'dataset-audit.json'}.")
    if sha256File(work / "reviews.json") != audit["review_sha256"]:
        raise DatasetError("A saved review changed during the audit. Run the audit again.")
    if not output.exists():
        freeze(work, output)
    verifyFrozen(output)
    verifyReviewedExport(work, output, audit)
    audit["freeze_sha256"] = sha256File(output / "freeze.json")
    saveJson(report / "dataset-audit.json", audit)
    writeAudit(report, audit, output)


# Generate a new curated queue without changing the full review or the source data.
def prepareMain(argv):
    parser = argparse.ArgumentParser(prog="python -m src.curate_dataset prepare", description="Prepare a curated review queue.",
                                     epilog="Use python -m src.curate_dataset freeze --help for auditing and freezing.")
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/annotation-review")
    parser.add_argument("--output-dir", type=Path, default=projectRoot / "outputs/reports/curated-review-v1")
    args = parser.parse_args(argv)
    try:
        curate(args.review_dir.resolve(), args.output_dir.resolve())
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


# Use the reviewed curated queue and store the dataset and audit separately.
def freezeMain(argv):
    parser = argparse.ArgumentParser(prog="python -m src.curate_dataset freeze", description="Audit, freeze, and verify approved photos.")
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/curated-review-v1")
    parser.add_argument("--output", type=Path, default=projectRoot / "datasets/processed/baseline_curated_v1")
    parser.add_argument("--report-dir", type=Path, default=projectRoot / "outputs/reports/curated-a1-a2")
    args = parser.parse_args(argv)
    try:
        auditAndFreeze(args.review_dir.resolve(), args.output.resolve(), args.report_dir.resolve())
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


# Route preparation and freezing through the same module.
def main():
    args = sys.argv[1:]
    if args and args[0] == "freeze":
        freezeMain(args[1:])
    elif args and args[0] == "prepare":
        prepareMain(args[1:])
    else:
        prepareMain(args)


if __name__ == "__main__":
    main()
