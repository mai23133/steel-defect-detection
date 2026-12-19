from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from src.common import config
from src.predict import load_model, predict, read_image
from src.validate_dataset import audit, parse


@pytest.mark.parametrize(
    "line", ["2 .5 .5 1 1", "0 nan .5 .1 .1", "0 .99 .5 .5 .2", "0 .5 .5 0 .1", "a b"]
)
def test_invalid_annotation(line):
    with pytest.raises(ValueError):
        parse(line, {0: "a"})


def test_full_frame():
    assert parse("0 .5 .5 1 1", {0: "a"}) == (0, (0.5, 0.5, 1, 1))


def test_audit(tmp_path):
    (tmp_path / "data.yaml").write_text(
        "names: [a]\ntrain: ../train/images\nval: ../valid/images"
    )
    for split in ("train", "valid"):
        images = tmp_path / split / "images"
        images.mkdir(parents=True)
        labels = images.parent / "labels"
        labels.mkdir()
        Image.new("RGB", (8, 8)).save(images / "one.png")
        (labels / "orphan.txt").touch()
        if split == "train":
            (labels / "one.txt").touch()
    r = audit(tmp_path, tmp_path / "summary.json")
    assert r["total_images"] == 2 and len(r["issues"]) == 2
    assert r["splits"]["train"]["empty_labels"] and r["splits"]["val"]["missing_labels"]
    assert len(r["cross_split_duplicates"]) == 1
    assert config(tmp_path / "data.local.yaml")["val"] == str(tmp_path / "valid/images")


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pt")


def test_bad_image(tmp_path):
    p = tmp_path / "invalid.jpg"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        read_image(p)


def test_format():
    model = Mock()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    box = SimpleNamespace(
        cls=np.array(0), conf=np.array(0.75), xyxy=np.array([[1, 2, 3, 4]])
    )
    model.predict.return_value = [
        SimpleNamespace(names={0: "a"}, boxes=[box], plot=lambda: image)
    ]
    r = predict(model, image)
    assert r["count"] == 1 and r["annotated"].size == (8, 8)
    assert r["detections"] == [
        dict(class_id=0, class_name="a", confidence=0.75, x1=1, y1=2, x2=3, y2=4)
    ]


def test_config():
    assert config("configs/baseline.yaml")["model"] == "yolo26n.pt"


def test_prepare_converts_polygon_only_in_copy(tmp_path, monkeypatch):
    from src.explore_dataset import prepare

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "data.yaml").write_text(
        "names: [steel]\ntrain: train/images\nval: valid/images"
    )
    polygon = "0 0.1 0.2 0.4 0.2 0.4 0.6"
    for split in ("train", "valid"):
        images = root / split / "images"
        images.mkdir(parents=True)
        labels = images.parent / "labels"
        labels.mkdir()
        Image.new("RGB", (8, 8), "white" if split == "train" else "black").save(
            images / "one.png"
        )
        (labels / "one.txt").write_text(polygon)
    original = audit(root)
    prepared = config(prepare(original))
    label = next((Path(prepared["train"]).parent / "labels").rglob("one.txt"))
    cls, box = parse(label.read_text(), original["names"])
    assert cls == 0 and box == pytest.approx((0.25, 0.4, 0.3, 0.4))
    assert (root / "train/labels/one.txt").read_text() == polygon


def test_prepared_version_tracks_content_config_and_cache(tmp_path, monkeypatch):
    from src.prepare_dataset import POLICY, prepare

    monkeypatch.chdir(tmp_path)
    root = Path("dataset")
    root.mkdir()
    (root / "data.yaml").write_text(
        "names: [steel]\ntrain: train/images\nval: val/images"
    )
    for i, split in enumerate(("train", "val")):
        images = root / split / "images"
        images.mkdir(parents=True)
        labels = images.parent / "labels"
        labels.mkdir()
        Image.new("L", (12, 8), i * 200).save(images / "one.png")
        (labels / "one.txt").write_text("0 .5 .5 .2 .2")
    r = audit(root)
    first = prepare(r)
    assert prepare(r) == first
    assert prepare(r, POLICY | {"seed": 43}) != first
    (root / "train/labels/one.txt").write_text("0 .5 .5 .4 .4")
    assert prepare(audit(root)) != first
    (root / "train/labels/one.txt").write_text("0 .5 .5 .2 .2")
    # A user-edited prepared label must not silently be reused.
    label = next((first.parent / "train/labels").rglob("*.txt"))
    label.write_text("")
    with pytest.raises(ValueError, match="cache differs"):
        prepare(r)


def test_transitive_group_split():
    from collections import Counter
    from src.prepare_dataset import POLICY, group_images, assign

    # a and b share a source; b and c are near copies from different names.
    rows = [
        dict(
            id=k,
            source=s,
            sha=k,
            phash=h,
            thumb=np.full((4, 4), v, dtype=np.int16),
            split="train" if k == "b" else "val",
            counts=Counter({0: 1}),
        )
        for k, s, h, v in [
            ("a", "X", 0, 10),
            ("b", "X", 255, 100),
            ("c", "Y", 254, 101),
            ("d", "D", 0, 50),
            ("e", "E", 0, 190),
        ]
    ]
    groups, pairs = group_images(rows, POLICY)
    assert len(groups) == 3 and len(pairs) == 1
    assert pairs[0]["original_cross_split"]
    splits = ["train", "val", "test"]
    result = assign(groups, [0], splits, POLICY)
    assert set(result.values()) == set(splits)
    assert result["a"] == result["b"] == result["c"]
    assert result == assign(groups, [0], splits, POLICY)


@pytest.mark.parametrize(
    "bad",
    [
        "1 .2 .2 .3 .3 .4 .4",
        "0 .2 .2 .2 .2 .2 .2",
        "0 .2 .2 1.2 .2 .3 .3",
        "0 .2 .2 .4 .4 .2 .4 .4 .2",
    ],
)
def test_bad_polygon_needs_review(bad):
    from src.prepare_dataset import normalize

    with pytest.raises(ValueError):
        normalize(bad, {0: "steel"})


def test_valid_concave_polygon():
    from src.prepare_dataset import normalize

    names = {1: "punching_hole"}
    line = normalize("1 0 0 1 0 1 1 .5 .5 0 1 0 0", names)
    assert parse(line, names) == (1, (0.5, 0.5, 1, 1))


def test_all_experiments_use_batch_two():
    spec = config("configs/experiments.yaml")
    baseline = config(spec["baseline"])
    assert baseline["batch"] == 2
    for changes in spec["runs"].values():
        assert (baseline | spec["shared"] | changes)["batch"] == 2


def test_restore_relocated_baseline_uses_local_weights(tmp_path, monkeypatch):
    import hashlib
    import json
    from src.tune import restore
    from src.validation import protocol
    from importlib.metadata import version

    cfg = dict(name="baseline", imgsz=640, batch=2, device=0)
    marker = tmp_path / "completed.json"
    marker.write_text(
        json.dumps(
            dict(
                config=cfg,
                fingerprint="fixture",
                val_map=0.5,
                weights="/previous/machine/best.pt",
            )
        )
    )
    best = tmp_path / "weights/best.pt"

    # Supply checkpoint bytes through a mock; the unit test never loads a model.
    def local_bytes(path):
        assert path == best
        return b"fixture"

    monkeypatch.setattr(Path, "read_bytes", local_bytes)
    reference = dict(
        original_val_map=0.5,
        validation=dict(
            settings=protocol(cfg),
            ultralytics=version("ultralytics"),
            mAP50_95=0.5,
            checkpoint_sha256=hashlib.sha256(b"fixture").hexdigest(),
        ),
    )
    assert restore(marker, cfg, "fixture", reference)["weights"] == str(best)
    with pytest.raises(ValueError, match="fingerprint"):
        restore(marker, cfg, "changed", reference)
    reference["validation"]["settings"]["split"] = "test"
    with pytest.raises(ValueError, match="protocol"):
        restore(marker, cfg, "fixture", reference)
