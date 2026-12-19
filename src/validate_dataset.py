"""Audit a Roboflow detection export without modifying its images or labels."""

import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from .common import config, save

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse(line, names):
    category, *coords = line.split()
    category = int(category)
    if len(coords) != 4:
        raise ValueError(
            f"Expected 4 bounding box values; found {len(coords)} (check polygon format)"
        )
    x, y, w, h = map(float, coords)
    if category not in names:
        raise ValueError("unknown class ID")
    if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
        raise ValueError("invalid size or coordinate")
    # Allow rounding at image edges in text exports.
    if min(x - w / 2, y - h / 2) < -1e-5 or max(x + w / 2, y + h / 2) > 1.00001:
        raise ValueError("box outside image")
    return category, (x, y, w, h)


def audit(root=Path("dataset"), report=Path("reports/dataset_summary.json")):
    root = root.resolve()
    if not (root / "data.yaml").exists():
        raise FileNotFoundError(
            "แตก Roboflow YOLO export ลง dataset/ ให้มี data.yaml และ split folders"
        )
    data = config(root / "data.yaml")
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if set(names) != set(range(len(names))) or data.get("nc", len(names)) != len(names):
        raise ValueError("Invalid class mapping")
    digest = hashlib.sha256((root / "data.yaml").read_bytes())
    groups = defaultdict(set)
    hashes = defaultdict(list)
    issues, splits, counts, resolutions, samples = [], {}, Counter(), Counter(), []
    for split in ("train", "val", "test"):
        if not data.get(split):
            if split == "test":
                continue
            raise ValueError(f"Missing {split}")
        folder = (root / data[split]).resolve()
        if not folder.is_relative_to(root) or not folder.is_dir():
            folder = root / data[split].removeprefix("../")
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        data[split] = str(folder)
        labels = folder.parent / "labels"
        images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXT)
        paired, backgrounds, missing = set(), [], []
        local = Counter()
        if not images:
            issues.append([split, "empty split"])
        for p in images:
            rel = str(p.relative_to(root))
            # Roboflow filenames can retain acquisition identifiers before the frame number.
            stem = p.name.split("_jpg.rf.")[0]
            if stem.startswith("img_") and stem.count("_") == 3:
                groups[stem.rsplit("_", 1)[0]].add(split)
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            hashes[sha].append((split, rel))
            digest.update((rel + sha).encode())
            try:
                with Image.open(p) as im:
                    im.load()
                    resolutions[f"{im.width}x{im.height}"] += 1
            except OSError as e:
                issues.append([rel, str(e)])
            label = labels / p.relative_to(folder).with_suffix(".txt")
            paired.add(label)
            if not label.exists():
                missing.append(rel)
                continue
            lines = label.read_bytes()
            digest.update(hashlib.sha256(lines).digest())
            boxes = []
            if not lines.strip():
                backgrounds.append(rel)
            for i, line in enumerate(lines.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    cls, box = parse(line, names)
                    boxes.append([names[cls], box])
                    counts[names[cls]] += 1
                    local[names[cls]] += 1
                except ValueError as e:
                    issues.append([str(label.relative_to(root)), i, str(e)])
            if boxes and len(samples) < 6:
                samples.append([str(p), boxes])
        for orphan in sorted(set(labels.rglob("*.txt")) - paired):
            issues.append([str(orphan.relative_to(root)), "orphan label"])
        splits[split] = dict(
            images=len(images),
            boxes=local,
            empty_labels=backgrounds,
            missing_labels=missing,
        )
    duplicates = [v for v in hashes.values() if len({split for split, _ in v}) > 1]
    data["path"] = str(root)
    if report is not None:
        (root / "data.local.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    result = dict(
        names=names,
        source=data.get("roboflow"),
        splits=splits,
        resolutions=resolutions,
        boxes={n: counts[n] for n in names.values()},
        issues=issues,
        cross_split_duplicates=duplicates,
        total_images=sum(s["images"] for s in splits.values()),
        fingerprint=digest.hexdigest(),
        samples=samples,
    )
    result["shared_filename_prefixes"] = {
        g: sorted(v) for g, v in groups.items() if len(v) > 1
    }
    result["max_min_box_ratio"] = (
        max(counts.values()) / min(result["boxes"].values())
        if all(result["boxes"].values())
        else None
    )
    if report is not None:
        save(report, result)
    return result


if __name__ == "__main__":
    result = audit()
    print(
        result["total_images"],
        "images;",
        len(result["issues"]),
        "issues; see reports/dataset_summary.json",
    )
    raise SystemExit(bool(result["issues"]))
