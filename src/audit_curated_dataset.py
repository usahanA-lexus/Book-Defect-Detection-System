
"""Audit reviewed labels, check split overlap, and freeze the curated dataset."""

# Functions in this file
# - auditReview(), writeAudit(), verifyReviewedExport(), auditAndFreeze(), main()

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2

from src.annotation_review import classes, freeze, loadJson, saveJson, verifyFrozen
from src.curate_dataset import fingerprint, possibleSameBooks, screenDuplicates, targets
from src.dataset_format import DatasetError, resolveInside, sha256File
from src.dataset_inspection import Box, parseBox
from src.dataset_utils import projectRoot
from src.preprocess import yoloRow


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


# Use the reviewed curated queue and store the dataset and audit separately.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/curated-review-v1")
    parser.add_argument("--output", type=Path, default=projectRoot / "datasets/processed/baseline_curated_v1")
    parser.add_argument("--report-dir", type=Path, default=projectRoot / "outputs/reports/curated-a1-a2")
    args = parser.parse_args()
    try:
        auditAndFreeze(args.review_dir.resolve(), args.output.resolve(), args.report_dir.resolve())
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()

