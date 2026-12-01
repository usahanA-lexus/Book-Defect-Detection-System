"""Prepare, serve, and freeze a local review of the eight book-defect classes."""

# Functions in this file
# - loadJson(), saveJson(), readVariants(), carryReviewedBoxes(), prepare(), makeSheets()
# - photoBytes(), saveReview(), freeze(), verifyFrozen(), serve(), main()

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.dataset_format import DatasetError, loadDataset, resolveInside, sha256File
from src.dataset_inspection import Box, labelFor, parseBox, splitFiles
from src.dataset_utils import projectRoot
from src.preprocess import roboflowSuffix, writeDataYaml, yoloRow
from src.review_geometry import alignExports, boxOverlap, imageFeatures, rotateBox, transformBox


classes = ["annotations", "chip", "crease", "mark", "nick", "spot", "stain", "tear"]
colors = ["#e277fe", "#78e8b0", "#65def8", "#ff78af", "#f6de76", "#b6a0ff", "#ff8c74", "#91b8ff"]
splits = ("train", "val", "test")


# Read a review file, or return the supplied default before work begins.
def loadJson(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


# Replace a review file only after the complete new record has been written.
def saveJson(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        part = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
    try:
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


# Read one image record for each export and group copies by their original filename.
def readVariants(dataset):
    groups = defaultdict(list)
    sourceSplits = {}
    hashSplits = {}
    for split in splits:
        issues = []
        images, _ = splitFiles(dataset, split, dataset.splits[split], issues)
        if issues or not images:
            raise DatasetError(f"Expected a readable {split} split.")
        for image in images:
            source = roboflowSuffix.sub("", image.stem)
            digest = sha256File(image)
            if sourceSplits.setdefault(source.casefold(), split) != split or hashSplits.setdefault(digest, split) != split:
                raise DatasetError(f"Resolve source photo overlap across splits before review: {source}")
            label = labelFor(image, dataset.yamlPath.parent)
            boxes = [
                parseBox(row, dataset.names)
                for row in label.read_text(encoding="utf-8-sig").splitlines() if row.strip()
            ]
            with Image.open(image) as photo:
                width, height = photo.size
            groups[split, source].append({
                "path": image.relative_to(dataset.yamlPath.parent).as_posix(),
                "width": width, "height": height, "turns": 0, "sha256": digest,
                "boxes": [{"classId": box.classId, "xyxy": box.xyxy} for box in boxes],
                "proposals": [],
            })
    return groups


# Carry forward hand-added boxes from the previous draft on the matching photo only.
def carryReviewedBoxes(groups, dataset):
    if dataset.yamlPath != projectRoot / "datasets/processed/baseline/data.yaml":
        return
    draft = projectRoot / "datasets/processed/baseline_review_draft"
    review = loadJson(draft / "review.json", {})
    for record in review.get("processed_review_decisions", []):
        if not record.get("added_mark_boxes_xyxy_pixels"):
            continue
        for variant in groups.get((record["split"], record["source_photo"]), []):
            path = draft / record["retained"]
            if variant["path"] != record["retained"] or not path.is_file() or variant["sha256"] != sha256File(path):
                continue
            label = labelFor(path, draft)
            boxes = [parseBox(row, dataset.names) for row in label.read_text(encoding="utf-8-sig").splitlines() if row.strip()]
            variant["boxes"] = [{"classId": box.classId, "xyxy": box.xyxy} for box in boxes]
            variant["reviewNote"] = "Includes previously reviewed mark boxes"


# Select review photos, check geometry, and divide each split into batches of 25–50 where possible.
def prepare(source, work):
    if (work / "manifest.json").exists():
        raise DatasetError("This review already has a manifest. Use another review directory for a new round.")
    dataset = loadDataset(source)
    if list(dataset.names.values()) != classes:
        raise DatasetError("Start from the prepared baseline with the eight project classes in their original order.")
    root = dataset.yamlPath.parent
    if work.is_relative_to(root) or root.is_relative_to(work):
        raise DatasetError("Use a review directory separate from the dataset.")
    groups = readVariants(dataset)
    carryReviewedBoxes(groups, dataset)
    work.mkdir(parents=True, exist_ok=True)
    entries = []
    cv2.setNumThreads(2)
    detector = cv2.SIFT_create(nfeatures=650)
    previous = loadJson(projectRoot / "outputs/reports/baseline-diagnostic/paired-label-audit.json", {})
    flagged = {
        (split, row["source"]): (row["left"], row["right"])
        for split, audit in previous.items() for row in audit["accepted"]
        if row["median_iou"] is not None and row["median_iou"] < 0.5
    }
    for (split, name), variants in sorted(groups.items()):
        variants.sort(key=lambda v: (-v["width"] * v["height"], v["path"]))
        main = variants[0]
        reasons = []
        score = 0
        alignment = None
        if any(
            min((x2-x1) * v["width"], (y2-y1) * v["height"]) * 640 / max(v["width"], v["height"]) < 8
            for v in variants for b in v["boxes"] for x1, y1, x2, y2 in [b["xyxy"]]
        ):
            reasons.append("Very small box at 640 px")
            score += 25
        if len(variants) > 1:
            small = variants[1]
            paths = {v["path"] for v in variants}
            if set(flagged.get((split, name), ())) & paths and set(flagged[split, name]) <= paths:
                reasons.append("Placement mismatch in earlier photo audit")
                score += 60
            alignment = alignExports(imageFeatures(root / small["path"], detector), imageFeatures(root / main["path"], detector))
            if alignment:
                main["turns"] = alignment["quarterTurns"]
                matrix = np.asarray(alignment["largeToSmall"])
                comparisons = [(main, small, matrix), (small, main, np.linalg.inv(matrix))]
                for donor, recipient, transform in comparisons:
                    for box in donor["boxes"]:
                        proposal = transformBox(box, transform)
                        if proposal is not None:
                            proposal["donor"] = donor["path"]
                            recipient["proposals"].append(proposal)
                agreed = sum(
                    any(
                        existing["classId"] == proposal["classId"]
                        and boxOverlap(existing["xyxy"], proposal["xyxy"]) >= 0.5
                        for existing in main["boxes"]
                    )
                    for proposal in main["proposals"]
                )
                if main["proposals"] and agreed * 2 < len(main["proposals"]):
                    reasons.append("Paired labels disagree after alignment")
                    score += 55
                if not alignment["clearOrientation"]:
                    reasons.append("Check photo orientation")
            else:
                reasons.append("Pair needs manual alignment and orientation check")
                score += 8
        entries.append({
            "id": len(entries) + 1, "source": name, "split": split,
            "variants": variants, "alignment": alignment, "reasons": reasons,
            "priority": score,
        })
    batches = []
    for split in splits:
        pool = sorted(
            (entry for entry in entries if entry["split"] == split),
            key=lambda entry: (-entry["priority"], entry["source"]),
        )
        count = math.ceil(len(pool) / 38)
        for i in range(count):
            selected = pool[i * len(pool) // count:(i + 1) * len(pool) // count]
            batches.append({"name": f"{split}-{i + 1:02}", "photos": [entry["id"] for entry in selected]})
    manifest = {
        "source": str(dataset.yamlPath), "sourceSha256": sha256File(dataset.yamlPath),
        "classes": classes, "colors": colors, "batches": batches, "entries": entries,
    }
    makeSheets(work, manifest)
    saveJson(work / "manifest.json", manifest)
    print(f"Prepared {len(entries)} source photos in {len(batches)} review batches at {work}")


# Render the first training batch in printable sheets with the original boxes.
def makeSheets(work, manifest):
    batch = manifest["batches"][0]
    photos = {entry["id"]: entry for entry in manifest["entries"]}
    root = Path(manifest["source"]).parent
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    for start in range(0, len(batch["photos"]), 8):
        rows = batch["photos"][start:start + 8]
        sheet = Image.new("RGB", (1220, 64 + 297 * math.ceil(len(rows) / 2)), "#eff3f8")
        draw = ImageDraw.Draw(sheet)
        draw.text((15, 14), f"{batch['name']} | Photos {start + 1}-{start + len(rows)} | Existing labels for review",
                  fill="#102639", font=font)
        for n, identifier in enumerate(rows):
            item = photos[identifier]
            variant = item["variants"][0]
            with Image.open(root / variant["path"]) as original:
                image = original.convert("RGB").rotate(-90 * variant["turns"], expand=True)
            image.thumbnail((580, 249))
            x, y = 14 + 606 * (n % 2), 49 + 297 * (n // 2)
            px = x + (580 - image.width) // 2
            sheet.paste(image, (px, y + 43))
            draw.text((x, y), f"#{identifier}  {item['source']}", fill="#102639", font=font)
            draw.text((x, y + 21), (item["reasons"] or ["Check existing boxes"])[0], fill="#38526a", font=small)
            for box in variant["boxes"]:
                l, t, r, b = rotateBox(box, variant["turns"])["xyxy"]
                pos = (px + l * image.width, y + 43 + t * image.height, px + r * image.width, y + 43 + b * image.height)
                color = colors[box["classId"]]
                draw.rectangle(pos, outline=color, width=2)
                draw.text((pos[0], max(y + 43, pos[1] - 15)), classes[box["classId"]],
                          fill=color, font=small, stroke_fill="#111821", stroke_width=2)
        sheet.save(work / f"{batch['name']}-sheet-{start // 8 + 1}.jpg", quality=92)


# Deliver an oriented photo at full source resolution without writing over the original.
@lru_cache(maxsize=8)
def photoBytes(path, turns):
    with Image.open(path) as original:
        picture = original.convert("RGB").rotate(-90 * turns, expand=True)
    result = BytesIO()
    picture.save(result, format="JPEG", quality=100, subsampling=0)
    return result.getvalue()


# Validate a reviewer decision and detect concurrent edits to the same photo.
def saveReview(path, entries, change, *, preserveSplits=False):
    if type(change.get("id")) is not int or change["id"] not in entries:
        raise DatasetError("Choose a photo in this review.")
    key = str(change["id"])
    records = loadJson(path, {})
    if change.get("revision") != records.get(key, {}).get("revision", 0):
        raise DatasetError("Someone saved this photo since you opened it. Refresh before editing.")
    if change.get("status") not in ("draft", "flagged", "approved"):
        raise DatasetError("Choose draft, flagged, or approved.")
    if change.get("targetSplit") not in splits:
        raise DatasetError("Choose a valid final split.")
    if preserveSplits and change["targetSplit"] != entries[change["id"]]["split"]:
        raise DatasetError("This curated comparison uses the original split for each photo.")
    variant, turns = change.get("variant"), change.get("turns")
    if type(variant) is not int or not 0 <= variant < len(entries[change["id"]]["variants"]):
        raise DatasetError("Invalid photo export.")
    if type(turns) is not int or not 0 <= turns <= 3:
        raise DatasetError("Invalid photo rotation.")
    for keyName in ("reviewer", "bookId", "note"):
        if not isinstance(change.get(keyName), str) or len(change[keyName]) > 2000:
            raise DatasetError(f"Invalid {keyName}.")
        change[keyName] = change[keyName].strip()
    if change["status"] in ("approved", "flagged") and not change["reviewer"]:
        raise DatasetError("Enter your name or initials before approving or flagging.")
    if change["status"] == "flagged" and not change["note"]:
        raise DatasetError("Add a note about what needs a second look.")
    boxes = change.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > 2000:
        raise DatasetError("Expected a list of boxes.")
    verified = []
    for box in boxes:
        cid, bounds = box.get("classId"), box.get("xyxy")
        if type(cid) is not int or not 0 <= cid < len(classes) or not isinstance(bounds, list) or len(bounds) != 4:
            raise DatasetError("Each box needs a valid class and four coordinates.")
        if not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in bounds):
            raise DatasetError("Box coordinates must be inside the photograph.")
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise DatasetError("Boxes need a positive width and height.")
        verified.append({"classId": cid, "xyxy": bounds})
    if not boxes and change["status"] == "approved" and change.get("confirmedClean") is not True:
        raise DatasetError("Confirm that you checked the entire image for target defects.")
    updated = {k: change[k] for k in ("variant", "turns", "status", "reviewer", "bookId", "note", "targetSplit")}
    updated.update(boxes=verified, revision=change["revision"] + 1, savedAt=datetime.now(timezone.utc).isoformat())
    records[key] = updated
    saveJson(path, records)
    return updated


# Publish an approved dataset in a new folder, with test pixels and hashes kept under heldout.
def freeze(work, output):
    manifest = loadJson(work / "manifest.json")
    reviews = loadJson(work / "reviews.json", {})
    pending = [e for e in manifest["entries"] if reviews.get(str(e["id"]), {}).get("status") != "approved"]
    if pending:
        raise DatasetError(f"{len(pending)} photographs still need approval before freezing.")
    source = Path(manifest["source"])
    if output.exists() or output.is_relative_to(source.parent) or source.parent.is_relative_to(output):
        raise DatasetError("Choose a new output folder separate from the original dataset.")
    if sha256File(source) != manifest["sourceSha256"]:
        raise DatasetError("The original dataset YAML changed after review preparation.")
    books = defaultdict(set)
    unknown = Counter()
    digests = defaultdict(set)
    planned = Counter()
    for item in manifest["entries"]:
        review = reviews[str(item["id"])]
        split = review.get("targetSplit", item["split"])
        if manifest.get("preserveSplits") and split != item["split"]:
            raise DatasetError("A curated review cannot move photos between splits.")
        planned[split] += 1
        book = review["bookId"].casefold()
        if book:
            books[book].add(split)
        else:
            unknown[split] += 1
        digests[item["variants"][review["variant"]]["sha256"]].add(split)
    if any(not planned[s] for s in splits):
        raise DatasetError("Keep at least one approved photo in each split.")
    conflicts = [book for book, seen in books.items() if len(seen) > 1]
    if conflicts or any(len(seen) > 1 for seen in digests.values()):
        raise DatasetError(f"Resolve book or photo overlap before freezing. Book IDs: {', '.join(conflicts)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {split: Counter({name: 0 for name in classes}) for split in splits}
    examples = {split: Counter({name: 0 for name in classes}) for split in splits}
    images = Counter()
    records = []
    with TemporaryDirectory(dir=output.parent, prefix=".review-export-") as temp:
        stage = Path(temp) / "dataset"
        for item in manifest["entries"]:
            scene = reviews[str(item["id"])]
            split = scene.get("targetSplit", item["split"])
            variant = item["variants"][scene["variant"]]
            path = resolveInside(source.parent, source.parent, variant["path"])
            if sha256File(path) != variant["sha256"]:
                raise DatasetError(f"Source image changed during review: {path.name}")
            root = stage / "heldout" if split == "test" else stage
            image = root / "images" / split / (item["source"] + path.suffix.lower())
            label = root / "labels" / split / (item["source"] + ".txt")
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            if scene["turns"]:
                with Image.open(path) as original:
                    picture = original.convert("RGB").rotate(-90 * scene["turns"], expand=True)
                    saveOptions = {"quality": 100, "subsampling": 0} if image.suffix in (".jpg", ".jpeg") else {}
                    picture.save(image, **saveOptions)
            else:
                shutil.copyfile(path, image)
            rows = [yoloRow(Box(b["classId"], tuple(b["xyxy"]))) for b in scene["boxes"]]
            label.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
            present = [classes[b["classId"]] for b in scene["boxes"]]
            counts[split].update(present)
            examples[split].update(set(present))
            images[split] += 1
            records.append({
                "source": item["source"], "sourceExport": variant["path"], "split": split, "originalSplit": item["split"],
                "reviewer": scene["reviewer"], "bookId": scene["bookId"],
                "image": image.relative_to(stage).as_posix(), "imageSha256": sha256File(image),
                "label": label.relative_to(stage).as_posix(), "labelSha256": sha256File(label),
            })
        writeDataYaml(stage / "data.yaml", classes, ("train", "val"))
        config = (stage / "data.yaml").read_text(encoding="utf-8")
        (stage / "evaluation.yaml").write_text(config + "test: heldout/images/test\n", encoding="utf-8")
        saveJson(stage / "freeze.json", {
            "approvedAt": datetime.now(timezone.utc).isoformat(),
            "images": images, "annotations": {s: sum(counts[s].values()) for s in splits},
            "classBoxes": counts, "classImages": examples, "unknownBookIds": unknown,
            "trainYamlSha256": sha256File(stage / "data.yaml"),
            "evaluationYamlSha256": sha256File(stage / "evaluation.yaml"), "files": records,
        })
        stage.rename(output)
    print(f"Frozen {sum(images.values())} approved photos at {output}. See freeze.json for split and class counts.")


# Verify all approved image, label, and YAML hashes against the freeze record.
def verifyFrozen(output):
    report = loadJson(output / "freeze.json")
    if report is None:
        raise DatasetError("No freeze record found.")
    checks = [("data.yaml", report["trainYamlSha256"]), ("evaluation.yaml", report["evaluationYamlSha256"])]
    checks.extend((entry[k], entry[k + "Sha256"]) for entry in report["files"] for k in ("image", "label"))
    for name, digest in checks:
        path = resolveInside(output, output, name)
        if not path.is_file() or sha256File(path) != digest:
            raise DatasetError(f"Frozen file missing or changed: {name}")
    print(f"Verified {len(report['files'])} frozen photos, labels, and both data YAML files.")


# Serve only the editor, its data, and the named source photos over localhost.
def serve(work, port):
    manifest = loadJson(work / "manifest.json")
    if manifest is None:
        raise DatasetError("Run prepare before opening the review editor.")
    entries = {item["id"]: item for item in manifest["entries"]}
    source = Path(manifest["source"]).parent
    page = Path(__file__).with_name("annotation_review.html")
    reviewPath = work / "reviews.json"
    lock = Lock()
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        # Return a small response without browser caching of review state.
        def reply(self, code, content, media="application/json"):
            body = content if isinstance(content, bytes) else json.dumps(content).encode()
            self.send_response(code)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        # Only serve the manifest photo IDs, rather than accepting file paths from browsers.
        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.reply(403, {"error": "Open the editor at its localhost URL."})
            path = urlparse(self.path).path
            try:
                if path == "/":
                    return self.reply(200, page.read_bytes(), "text/html; charset=utf-8")
                if path == "/manifest":
                    return self.reply(200, {k: v for k, v in manifest.items() if k != "source"})
                if path == "/reviews":
                    return self.reply(200, loadJson(reviewPath, {}))
                if path.startswith("/photo/"):
                    _, _, identifier, variant, turns = path.split("/")
                    entry = entries[int(identifier)]
                    variant, turns = int(variant), int(turns)
                    if variant < 0 or not 0 <= turns <= 3:
                        raise ValueError("Invalid photo variant.")
                    photo = resolveInside(source, source, entry["variants"][variant]["path"])
                    return self.reply(200, photoBytes(photo, turns), "image/jpeg")
            except (ValueError, OSError, KeyError, IndexError):
                return self.reply(404, {"error": "Could not open that review photo."})
            self.reply(404, {"error": "Review resource not found."})

        # Accept edits from this editor and serialize simultaneous updates.
        def do_POST(self):
            origin = self.headers.get("Origin")
            if self.headers.get("Host") != host or origin not in (None, f"http://{host}"):
                return self.reply(403, {"error": "Save from the local review editor."})
            if self.path != "/reviews":
                return self.reply(404, {"error": "Review resource not found."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 750000:
                    raise DatasetError("Review record is too large or empty.")
                request = json.loads(self.rfile.read(size))
                with lock:
                    saved = saveReview(reviewPath, entries, request, preserveSplits=manifest.get("preserveSplits", False))
                return self.reply(200, saved)
            except (ValueError, OSError, TypeError, AttributeError) as error:
                return self.reply(400, {"error": str(error)})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Annotation reviewer: http://{host}/", flush=True)
        server.serve_forever()


# Run preparation, the local editor, approved export, or frozen file verification.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "serve", "freeze", "verify"))
    parser.add_argument("--review-dir", type=Path, default=projectRoot / "outputs/reports/annotation-review")
    parser.add_argument("--dataset", type=Path, default=projectRoot / "datasets/processed/baseline/data.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    work = args.review_dir.resolve()
    try:
        if args.command == "prepare":
            prepare(args.dataset, work)
        elif args.command == "serve":
            serve(work, args.port)
        elif args.output is None:
            parser.error("freeze and verify require --output.")
        elif args.command == "freeze":
            freeze(work, args.output.resolve())
        else:
            verifyFrozen(args.output.resolve())
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

