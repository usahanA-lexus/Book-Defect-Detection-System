"""Read the file layout and class mapping of a YOLO detection export."""

# Functions in this file
# - readYaml()
# - resolveInside()
# - readClassNames()
# - loadDataset()
# - sha256File()
# - writeJson()

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re


splitFolders = {"train": ("train",), "val": ("valid", "val"), "test": ("test",)}
imageSuffixes = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm", ".heic"}


class DatasetError(ValueError):
    """A dataset or export could not be opened or validated."""


@dataclass
class Dataset:
    yamlPath: Path
    root: Path
    names: dict[int, str]
    splits: dict[str, tuple[Path, ...]]
    roboflow: dict[str, str | int]


# Read a YAML file and check that it contains a set of key-value pairs.
def readYaml(path: Path) -> dict:
    import yaml

    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except UnicodeError:
        raise DatasetError(f"Expected UTF-8 text in {path}.") from None
    except yaml.YAMLError as error:
        location = ""
        mark = getattr(error, "problem_mark", None)
        if mark is not None:
            location = f" at line {mark.line + 1}"
        raise DatasetError(f"Invalid YAML in {path}{location}.") from None
    if not isinstance(content, dict):
        raise DatasetError(f"Expected a YAML mapping in {path}.")
    return content


# Resolve a relative path and make sure it stays inside the dataset folder.
def resolveInside(root: Path, base: Path, value: str) -> Path:
    relative = Path(value)
    # An export can contain Windows paths even if we open it on another OS.
    winPath = PureWindowsPath(value)
    if relative.is_absolute() or winPath.anchor or ":" in value or "\x00" in value:
        raise DatasetError(f"Expected a relative dataset path, got {value!r}.")
    candidate = (base / value.replace("\\", "/")).resolve()
    if not candidate.is_relative_to(root):
        raise DatasetError(f"Dataset path goes outside {root}: {value!r}.")
    return candidate


# Check the class names and return them in numeric ID order.
def readClassNames(config: dict) -> dict[int, str]:
    names = config.get("names")
    # YOLO exports can list names in order or give each name an explicit ID.
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise DatasetError("data.yaml must define a nonempty names list or class-ID mapping.")

    indexed = {}
    for key, name in names.items():
        if isinstance(key, bool) or not re.fullmatch(r"[0-9]+", str(key)):
            raise DatasetError(f"Invalid class index {key!r} in data.yaml.")
        index = int(key)
        if index in indexed or not isinstance(name, str) or not name.strip():
            raise DatasetError(f"Duplicate class index or invalid class name at index {index}.")
        indexed[index] = name.strip()

    declaredCount = config.get("nc", len(indexed))
    if type(declaredCount) is not int or declaredCount != len(indexed):
        raise DatasetError("The nc value in data.yaml does not match the number of classes.")
    if sorted(indexed) != list(range(len(indexed))) or len(set(indexed.values())) != len(indexed):
        raise DatasetError("Class IDs must start at 0 and be contiguous, with unique names.")
    return dict(sorted(indexed.items()))


# Find data.yaml and read the class names and split paths.
def loadDataset(path: Path) -> Dataset:
    """Read a YOLO export without changing its data.yaml or original files."""
    path = path.expanduser().resolve()
    if path.is_dir():
        yamlFiles = sorted(
            candidate for candidate in path.rglob("data.yaml")
            if candidate.is_file() and candidate.resolve().is_relative_to(path)
        )
        if len(yamlFiles) != 1:
            raise DatasetError(f"Expected one data.yaml under {path}; found {len(yamlFiles)}.")
        yamlPath = yamlFiles[0]
    elif path.is_file():
        yamlPath = path
    else:
        raise DatasetError(f"Dataset not found at {path}. Import a YOLOv8 ZIP or pass a dataset directory.")
    config = readYaml(yamlPath)
    names = readClassNames(config)
    base = yamlPath.parent.resolve()
    rootSpec = config.get("path") or "."
    if not isinstance(rootSpec, str):
        raise DatasetError("data.yaml path must be a directory path.")
    root = resolveInside(base, base, rootSpec)
    splits = {}
    for split, folders in splitFolders.items():
        value = config.get(split)
        if value is None or value == "":
            splits[split] = ()
            continue
        values = value if isinstance(value, list) else [value]
        if any(not isinstance(item, str) or not item.strip() for item in values):
            raise DatasetError(f"data.yaml {split} must contain one or more relative image paths.")
        sources = []
        for item in values:
            item = item.strip().replace("\\", "/")
            # Roboflow sometimes adds ../ even though the split is next to data.yaml.
            if root == base and item.rstrip("/") in {f"../{folder}/images" for folder in folders}:
                item = item[3:]
            sources.append(resolveInside(base, root, item))
        splits[split] = tuple(dict.fromkeys(sources))
    if not any(splits.values()):
        raise DatasetError("data.yaml must specify at least one of train, val, or test.")

    details = config.get("roboflow")
    roboflow = {}
    if isinstance(details, dict):
        roboflow = {
            key: details[key]
            for key in ("workspace", "project", "version", "license")
            if type(details.get(key)) in (str, int)
        }
    return Dataset(yamlPath, root, names, splits, roboflow)


# Hash a file in chunks so we can compare or track its contents.
def sha256File(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Save data as readable UTF-8 JSON.
def writeJson(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
