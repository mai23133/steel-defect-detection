"""Prepare reproducible, source-grouped splits from a local Roboflow export."""

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .common import config, save
from .validate_dataset import EXT, audit, parse

POLICY = dict(
    version=2,
    seed=42,
    ratios=[0.7, 0.2, 0.1],
    phash_distance=6,
    thumbnail_mae=2.5,
    grouping="source token across views + exact/near connected components",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(line, names):
    fields = line.split()
    if len(fields) == 5:
        parse(line, names)
        return line
    if len(fields) < 7 or len(fields) % 2 != 1:
        raise ValueError("Expected detection box or polygon with paired coordinates")
    pts = np.asarray(fields[1:], dtype=float).reshape(-1, 2)
    if not np.all((pts >= 0) & (pts <= 1)):
        raise ValueError("Polygon coordinates outside normalized image")
    if np.array_equal(pts[0], pts[-1]):
        pts = pts[:-1]
    # Non-adjacent edges must not intersect. A concave simple polygon is valid.
    if len(pts) < 3 or len(np.unique(pts, axis=0)) != len(pts):
        raise ValueError("Polygon has repeated or insufficient vertices")
    edges = list(zip(pts, np.roll(pts, -1, axis=0)))

    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    area2 = sum(a[0] * b[1] - a[1] * b[0] for a, b in edges)
    if abs(area2) < 1e-14:
        raise ValueError("Polygon has zero area")
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges[i + 2 :], i + 2):
            if i == 0 and j == len(edges) - 1:
                continue
            if np.any(
                np.maximum(np.minimum(a, b), np.minimum(c, d))
                > np.minimum(np.maximum(a, b), np.maximum(c, d))
            ):
                continue
            if (
                turn(a, b, c) * turn(a, b, d) <= 0
                and turn(c, d, a) * turn(c, d, b) <= 0
            ):
                raise ValueError("Polygon has intersecting edges")
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    converted = " ".join([fields[0], *map(str, (lo + hi) / 2), *map(str, hi - lo)])
    parse(converted, names)
    return converted


def visual_signature(path):
    with Image.open(path) as im:
        gray = im.convert("L")
        thumb = np.asarray(
            gray.resize((128, 64), Image.Resampling.LANCZOS), dtype=np.int16
        )
        small = np.asarray(
            gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32
        )
    low = cv2.dct(small)[:8, :8].ravel()[1:]
    bits = np.packbits(low > np.median(low))
    return int.from_bytes(bits.tobytes()), thumb


def group_images(rows, policy):
    parent = list(range(len(rows)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    pairs = []
    for i, row in enumerate(rows):
        for key in [("source", row["source"]), ("bytes", row["sha"])]:
            j = first.setdefault(key, i)
            parent[find(i)] = find(j)
        for j in range(i):
            other = rows[j]
            distance = (row["phash"] ^ other["phash"]).bit_count()
            if distance > policy["phash_distance"]:
                continue
            mae = float(np.abs(row["thumb"] - other["thumb"]).mean())
            if mae <= policy["thumbnail_mae"]:
                parent[find(i)] = find(j)
                pairs.append(
                    dict(
                        a=other["id"],
                        b=row["id"],
                        hamming=distance,
                        mae=mae,
                        exact=row["sha"] == other["sha"],
                        original_cross_split=row["split"] != other["split"],
                    )
                )
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return list(groups.values()), pairs


def assign(groups, names, splits, policy):
    """Greedy multivariate balance, followed by improving whole-group moves."""
    groups = list(groups)
    random.Random(policy["seed"]).shuffle(groups)
    groups.sort(key=len, reverse=True)
    ratios = np.asarray(policy["ratios"][: len(splits)])
    ratios = ratios / ratios.sum()
    vectors = []
    for group in groups:
        counts = sum((r["counts"] for r in group), Counter())
        vectors.append(np.array([len(group), 1, *(counts[k] for k in names)]))
    target = ratios[:, None] * np.sum(vectors, axis=0)
    current = np.zeros_like(target)

    def cost(state):
        return np.sum(((state - target) / np.maximum(target, 1)) ** 2)

    destinations = []
    if len(groups) < len(splits):
        raise ValueError("Insufficient independent groups for requested splits")
    for index, v in enumerate(vectors):
        deltas = [np.eye(len(splits))[:, i, None] * v for i in range(len(splits))]
        empty = [i for i in range(len(splits)) if current[i, 1] == 0]
        eligible = empty if len(empty) == len(vectors) - index else range(len(splits))
        i = min(eligible, key=lambda j: cost(current + deltas[j]))
        current += deltas[i]
        destinations.append(i)
    for _ in range(20):
        changed = False
        for j, v in enumerate(vectors):
            old = destinations[j]
            if current[old, 1] == 1:
                continue
            best, score = old, cost(current)
            current[old] -= v
            for i in range(len(splits)):
                current[i] += v
                candidate = cost(current)
                if candidate < score - 1e-12:
                    best, score = i, candidate
                current[i] -= v
            current[best] += v
            destinations[j] = best
            changed |= old != best
        if not changed:
            break
    # Swapping two groups can improve balance after single moves reach a local minimum.
    rng = random.Random(policy["seed"])
    for _ in range(20 * len(groups)):
        a, b = rng.choices(range(len(groups)), k=2)
        i, j = destinations[a], destinations[b]
        if i == j:
            continue
        delta = vectors[b] - vectors[a]
        before = cost(current)
        current[i] += delta
        current[j] -= delta
        if cost(current) < before - 1e-12:
            destinations[a], destinations[b] = j, i
        else:
            current[i] -= delta
            current[j] += delta
    if len(set(destinations)) != len(splits):
        raise ValueError("Insufficient independent groups for requested splits")
    return {r["id"]: splits[i] for group, i in zip(groups, destinations) for r in group}


def prepare(report, policy=None):
    policy = POLICY if policy is None else policy
    root = Path("dataset").resolve()
    original = config(root / "data.local.yaml")
    names = report["names"]
    splits = list(report["splits"])
    if any(len(issue) != 3 for issue in report["issues"]) or any(
        s["missing_labels"] for s in report["splits"].values()
    ):
        raise ValueError("Resolve dataset integrity errors before preparation")
    rows, fixes = [], []
    for split in splits:
        folder = Path(original[split])
        for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXT):
            rel = image.relative_to(folder)
            label = folder.parent / "labels" / rel.with_suffix(".txt")
            lines, counts = [], Counter()
            for number, line in enumerate(label.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    corrected = normalize(line, names)
                except ValueError as exc:
                    raise ValueError(f"{label}:{number}: {exc}") from exc
                if corrected != line:
                    fixes.append(
                        dict(
                            file=str(label.relative_to(root)),
                            line=number,
                            original=line,
                            corrected=corrected,
                            method="axis-aligned min/max envelope",
                        )
                    )
                lines.append(corrected)
                counts[int(corrected.split()[0])] += 1
            match = re.fullmatch(r"img_\d+_([A-Za-z0-9]+)_\d+_jpg\.rf\..+", image.name)
            phash, thumb = visual_signature(image)
            key = str(image.relative_to(root))
            rows.append(
                dict(
                    id=key,
                    source=match[1] if match else key,
                    split=split,
                    image=image,
                    sha=file_hash(image),
                    label="\n".join(lines),
                    counts=counts,
                    phash=phash,
                    thumb=thumb,
                )
            )
    groups, pairs = group_images(rows, policy)
    assignment = assign(groups, names, splits, policy)
    manifest = {
        r["id"]: dict(
            split=assignment[r["id"]],
            group=min(x["id"] for x in group),
            source=r["source"],
            image_sha256=r["sha"],
            label_sha256=hashlib.sha256(r["label"].encode()).hexdigest(),
        )
        for group in groups
        for r in group
    }
    fingerprint = digest([policy, report["fingerprint"], manifest])
    target = Path("experiments/prepared").resolve() / fingerprint
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (
        original
        | {s: str(target / s / "images") for s in splits}
        | dict(path=str(target))
    )

    def paths(base, row):
        # Include original split/subfolders to avoid colliding basenames.
        source, _, *tail = Path(row["id"]).parts
        sub = Path(source, *tail)
        folder = base / assignment[row["id"]]
        return folder / "images" / sub, folder / "labels" / sub.with_suffix(".txt")

    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "data"
            for r in rows:
                image, label = paths(stage, r)
                image.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(r["image"], image)
                label.write_text(r["label"])
            (stage / "data.yaml").write_text(yaml.safe_dump(data))
            save(stage / "manifest.json", manifest)
            try:
                os.rename(stage, target)
            except OSError:
                if not target.is_dir():
                    raise
    if (
        config(target / "data.yaml") != data
        or json.loads((target / "manifest.json").read_text()) != manifest
    ):
        raise ValueError("Prepared metadata differs from requested version")
    for r in rows:
        image, label = paths(target, r)
        if (
            file_hash(image) != r["sha"]
            or file_hash(label) != manifest[r["id"]]["label_sha256"]
        ):
            raise ValueError(f"Prepared cache differs from manifest: {image}")
    checked = audit(target, report=None)
    if (
        checked["issues"]
        or checked["total_images"] != len(rows)
        or checked["shared_filename_prefixes"]
        or checked["cross_split_duplicates"]
        or any(s["missing_labels"] for s in checked["splits"].values())
    ):
        raise ValueError("Prepared dataset failed independent audit")
    crossing = [g for g in groups if len({assignment[r["id"]] for r in g}) > 1]
    if crossing:
        raise ValueError("Group leakage")
    checked.update(
        content_fingerprint=checked["fingerprint"],
        fingerprint=fingerprint,
        original_fingerprint=report["fingerprint"],
        groups=len(groups),
        policy=policy,
        normal_images=sum(len(s["empty_labels"]) for s in checked["splits"].values()),
    )
    save("reports/prepared_dataset_summary.json", checked)
    save(
        "reports/dataset_fixes.json",
        dict(
            fingerprint=fingerprint,
            images_before=len(rows),
            images_after=checked["total_images"],
            boxes_before=sum(report["boxes"].values()),
            boxes_after=sum(checked["boxes"].values()),
            fixes=fixes,
        ),
    )
    save(
        "reports/data_leakage_report.json",
        dict(
            fingerprint=fingerprint,
            policy=policy,
            original_shared_prefixes=report["shared_filename_prefixes"],
            original_exact_cross_split=report["cross_split_duplicates"],
            original_cross_split_groups=sum(
                len({r["split"] for r in g}) > 1 for g in groups
            ),
            groups=len(groups),
            prepared_cross_split_groups=len(crossing),
            prepared_cross_split_near_pairs=sum(
                assignment[p["a"]] != assignment[p["b"]] for p in pairs
            ),
            image_pairs_examined=len(rows) * (len(rows) - 1) // 2,
            original_cross_split_near_pairs=sum(
                p["original_cross_split"] and not p["exact"] for p in pairs
            ),
            visual_review="See docs/DATASET.md for original cross-split image pairs and observed edge geometry.",
            prepared_exact_cross_split=checked["cross_split_duplicates"],
            near_pairs=pairs,
            groups_per_split={
                s: sum(assignment[g[0]["id"]] == s for g in groups) for s in splits
            },
            manifest=str(target / "manifest.json"),
            interpretation="Source token may identify an acquisition across views. Physical workpiece identity is unconfirmed. Threshold search cannot exclude cropped or translated duplicates.",
        ),
    )
    return target / "data.yaml"
