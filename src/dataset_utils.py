"""Import and inspect YOLO object-detection datasets."""

# Functions in this file
# - matchesFile()
# - extractZip()
# - safeName()
# - saveExport()
# - downloadZip()
# - parseArgs()
# - main()

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import sys
from tempfile import TemporaryDirectory
import time
from typing import Callable, IO
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from src.dataset_format import DatasetError, imageSuffixes, loadDataset, readYaml, sha256File, writeJson


projectRoot = Path(__file__).resolve().parents[1]


# Compare a ZIP entry with the copy we already saved.
def matchesFile(source: IO[bytes], path: Path) -> bool:
    with path.open("rb") as saved:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            if saved.read(len(chunk)) != chunk:
                return False
        return saved.read(1) == b""


# Check the archive entries and extract them into the chosen folder.
def extractZip(archive: Path, dest: Path) -> None:
    """Validate member names before Windows extraction can normalize them."""
    seen: dict[tuple[str, ...], str] = {}
    with ZipFile(archive) as export:
        for member in export.infolist():
            name = member.orig_filename.replace("\\", "/")
            parts = name.removesuffix("/").split("/")
            # Windows can treat two ZIP paths with different casing as the same file.
            key = tuple(part.casefold() for part in parts)
            if (
                any(
                    not part
                    or part.endswith((".", " "))
                    or re.search(r'[<>:"|?*\x00-\x1f]', part)
                    or PureWindowsPath(part).is_reserved()
                    for part in parts
                )
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise DatasetError(f"Unsafe ZIP member {member.orig_filename!r}.")
            target = dest.joinpath(*parts)
            if key in seen:
                # Our Roboflow export repeats data.yaml. Accept repeats with identical bytes.
                if (
                    seen[key] == member.orig_filename
                    and not name.endswith("/")
                    and target.is_file()
                    and member.file_size == target.stat().st_size
                ):
                    with export.open(member) as source:
                        if matchesFile(source, target):
                            continue
                raise DatasetError(f"Conflicting ZIP member {member.orig_filename!r}.")
            seen[key] = member.orig_filename
            if member.is_dir() or name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with export.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


# Turn an export name into a folder name that works on Windows.
def safeName(value: str) -> str:
    name = re.sub(r"[^\w.-]+", "-", value).strip("-.")
    if not name:
        return "dataset"
    return f"dataset-{name}" if PureWindowsPath(name).is_reserved() else name


# Set up a new import with the original ZIP, extracted files, and source details.
def saveExport(
    rawDir: Path,
    name: str,
    writeZip: Callable[[Path], object],
    sourceInfo: dict,
) -> Path:
    dest = rawDir / safeName(name)
    if os.path.lexists(dest):
        raise DatasetError(f"Dataset already exists at {dest}.")
    rawDir.mkdir(parents=True, exist_ok=True)
    # Keep a failed import out of the final dataset folder.
    with TemporaryDirectory(prefix=".import-", dir=rawDir) as tempDir:
        stage = Path(tempDir) / "export"
        stage.mkdir()
        archive = stage / "export.zip"
        writeZip(archive)
        extracted = stage / "dataset"
        extractZip(archive, extracted)
        dataset = loadDataset(extracted)
        if not any(path.is_file() and path.suffix.lower() in imageSuffixes for path in extracted.rglob("*")):
            raise DatasetError("The ZIP contains no supported image files.")
        writeJson(
            stage / "source.json",
            {
                **sourceInfo,
                "format": "yolov8",
                "imported_at_utc": datetime.now(timezone.utc).isoformat(),
                "archive_sha256": sha256File(archive),
                "data_yaml": dataset.yamlPath.relative_to(stage).as_posix(),
                "export_metadata": dataset.roboflow,
            },
        )
        if os.path.lexists(dest):
            raise DatasetError(f"Dataset already exists at {dest}.")
        stage.rename(dest)
    return dest


# Wait for Roboflow to prepare the export and download its ZIP.
def downloadZip(output: Path, workspace: str, project: str, version: int, apiKey: str) -> None:
    """Request a version export and stream the unmodified ZIP to local staging."""
    request = Request(f"https://api.roboflow.com/{workspace}/{project}/{version}/yolov8?nocache=true")
    request.add_unredirected_header("Authorization", f"Bearer {apiKey}")
    request.add_header("Accept", "application/json")

    try:
        # A 202 response means Roboflow is still preparing the ZIP.
        deadline = time.monotonic() + 180
        while True:
            with urlopen(request, timeout=20) as response:
                if response.status != 202:
                    payload = json.load(response)
                    break
            if time.monotonic() >= deadline:
                raise DatasetError("The export is still preparing. Retry once it is ready or use a YOLOv8 ZIP.")
            time.sleep(3)

        export = payload.get("export") if isinstance(payload, dict) else None
        link = export.get("link") if isinstance(export, dict) else None
        linkError = "Roboflow returned no HTTPS export link. Check the version or use a YOLOv8 ZIP."
        if not isinstance(link, str):
            raise DatasetError(linkError)
        try:
            url = urlsplit(link)
        except ValueError:
            raise DatasetError(linkError) from None
        if url.scheme != "https" or not url.hostname:
            raise DatasetError(linkError)
        with urlopen(link, timeout=30) as response, output.open("xb") as archive:
            shutil.copyfileobj(response, archive)
    except HTTPError as error:
        hints = {
            401: "Check the private API key for this workspace.",
            403: "Check that the private API key can access this workspace and version.",
            404: "Check the workspace, project, and generated version identifiers.",
            429: "Retry after the Roboflow rate limit resets.",
        }
        hint = hints.get(error.code, "Retry the export or download a YOLOv8 ZIP from your browser.")
        raise DatasetError(f"Roboflow download failed (HTTP {error.code}). {hint}") from None
    except (URLError, TimeoutError):
        raise DatasetError("Could not reach Roboflow. Retry or import a YOLOv8 ZIP from your browser.") from None
    except (json.JSONDecodeError, UnicodeError):
        raise DatasetError("Roboflow returned an invalid export response. Try a YOLOv8 ZIP.") from None


# Read the command and options supplied in the terminal.
def parseArgs(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manual = commands.add_parser("import-zip", help="Import a downloaded YOLOv8 ZIP.")
    manual.add_argument("--zip", required=True, type=Path)

    download = commands.add_parser("download", help="Get a generated Roboflow export using ROBOFLOW_API_KEY.")
    download.add_argument("--workspace", required=True)
    download.add_argument("--project", required=True)
    download.add_argument("--version", required=True, type=int)

    inspect = commands.add_parser("inspect", help="Inspect a YOLO dataset and generate reports.")
    inspect.add_argument("--dataset", required=True, type=Path, help="Import directory, dataset root, or data.yaml.")
    inspect.add_argument(
        "--output-dir",
        dest="outputDir",
        metavar="OUTPUT_DIR",
        type=Path,
        help="Optional path for a new report directory.",
    )
    return parser.parse_args(argv)


# Run the requested import, download, or inspection.
def main(argv: list[str] | None = None) -> int:
    args = parseArgs(argv)
    try:
        apiKey = ""
        if args.command == "download":
            if args.version < 1 or any(
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", slug) for slug in (args.workspace, args.project)
            ):
                raise DatasetError("Use Roboflow workspace and project slugs and a positive version number.")
            apiKey = os.environ.get("ROBOFLOW_API_KEY", "").strip()
            if not apiKey:
                raise DatasetError("Set ROBOFLOW_API_KEY to your private workspace key, or use import-zip.")
        settings = readYaml(projectRoot / "config.yaml")["dataset"]
        rawDir = projectRoot / settings["raw_dir"]
        if args.command == "inspect":
            from src.dataset_inspection import inspectDataset

            dataset = loadDataset(args.dataset)
            rawRoot = rawDir.resolve()
            if dataset.yamlPath.is_relative_to(rawRoot):
                name = dataset.yamlPath.relative_to(rawRoot).parts[0]
            else:
                name = dataset.yamlPath.parent.name
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            reportDir = args.outputDir or (projectRoot / settings["reports_dir"] / safeName(name) / timestamp)
            reportDir = reportDir.expanduser().resolve()
            if reportDir.is_relative_to(rawRoot) or reportDir.is_relative_to(dataset.yamlPath.parent):
                raise DatasetError("Save reports outside the source dataset and raw data directory.")
            summary = inspectDataset(dataset, reportDir, settings["samples_per_class"])
            print(f"Inspected {summary['totals']['images_found']} image files.")
            print(f"Reports: {reportDir}")
            return 0

        sourceInfo = {"requested_source_url": settings["source_url"]}
        if args.command == "import-zip":
            archive = args.zip.expanduser().resolve()
            if not archive.is_file():
                raise DatasetError(f"ZIP not found: {archive}")
            dest = saveExport(
                rawDir, archive.stem, lambda path: shutil.copyfile(archive, path),
                {**sourceInfo, "method": "manual_zip", "archive_filename": archive.name},
            )
        else:
            dest = saveExport(
                rawDir, f"{args.workspace}-{args.project}-v{args.version}",
                lambda path: downloadZip(path, args.workspace, args.project, args.version, apiKey),
                {
                    **sourceInfo, "method": "roboflow_api", "workspace": args.workspace,
                    "project": args.project, "version": args.version,
                },
            )
        print(f"Imported dataset: {dest}")
        return 0
    except ModuleNotFoundError as error:
        print(f"Error: Missing dependency {error.name}. Install the project requirements.", file=sys.stderr)
    except (DatasetError, OSError, BadZipFile, RuntimeError, NotImplementedError) as error:
        print(f"Error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
