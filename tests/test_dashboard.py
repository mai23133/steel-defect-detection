import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.image_utils import crop_defect, png, sample_images
from src.inspection import MAX_HISTORY, crops_zip, detection_csv, history_export, record, remember
from src.model_manager import CLASSES, RUNS, available_models, preferred
from src.performance import METRICS, pr_metrics, read, training_row

ROOT = Path(__file__).resolve().parents[1]


def button(at, name):
    return next(b for b in at.button if b.label == name)


def test_missing_checkpoints(tmp_path, monkeypatch):
    monkeypatch.delenv("STEEL_MODEL", raising=False)
    monkeypatch.delenv("STEEL_PREVIEW", raising=False)
    assert preferred(available_models(tmp_path)) is None
    # Reference an existing real checkpoint without copying or changing its bytes.
    for name in ("Baseline", "Run 02"):
        path = Path("experiments") / RUNS[name] / "weights/best.pt"
        if not path.exists():
            pytest.skip("Local checkpoint absent")
        local = tmp_path / path
        local.parent.mkdir(parents=True)
        local.symlink_to(ROOT / path)
        assert preferred(available_models(tmp_path)) == name
    monkeypatch.setenv("STEEL_MODEL", "baseline")
    assert preferred(available_models(tmp_path)) == "Baseline"


@pytest.mark.parametrize("score,status", [(None, "NO DEFECT DETECTED"), (.3, "REVIEW REQUIRED"), (.65, "DEFECT DETECTED")])
def test_status_crop_and_export(score, status):
    image = Image.new("RGB", (300, 80))
    row = dict(x1=0, y1=1, x2=299.5, y2=2, class_id=2, class_name="welding_line", confidence=score)
    entry = record("edge.png", image, {"Model name": "unit test", "Review threshold": .65},
                   {"detections": [] if score is None else [row], "inference_ms": 0})
    assert entry["Status"] == status
    assert list(csv.DictReader(io.StringIO(detection_csv(entry).decode("utf-8-sig"))))[0]["Model name"] == "unit test"
    archive = zipfile.ZipFile(io.BytesIO(crops_zip(image, entry, True)))
    assert json.loads(archive.read("inspection.json")) == entry
    if score is not None:
        region = crop_defect(image, row)
        assert region.size == (300, 38)
        assert region.tobytes() != crop_defect(image, row, True).tobytes()
        assert Image.open(archive.open("1_welding_line.png")).size == region.size


def test_bounded_history():
    history = []
    for i in range(MAX_HISTORY + 1):
        remember(history, {"Inspection ID": str(i)}, png(Image.new("RGB", (2, 2))))
    assert len(history) == MAX_HISTORY and history[-1][0]["Inspection ID"] == "1"
    assert history_export(history)[0]["Result image (PNG base64)"]


@pytest.mark.parametrize("name,run", RUNS.items())
def test_best_row_matches_repository_csv(name, run):
    directory = ROOT / "experiments" / run
    with (directory / "results.csv").open() as file:
        source = list(csv.DictReader(file))
    expected = max(source, key=lambda row: float(row[METRICS["mAP50-95"]]))
    summary, _ = training_row(name, directory)
    assert summary["Actual epochs"] == len(source)
    assert summary["Best epoch"] == int(expected["epoch"])
    for label, key in METRICS.items():
        assert summary[label] == float(expected[key])


def test_evaluation_legend_provenance():
    svg = read(ROOT / "experiments/evaluation/final_test/BoxPR_curve.svg")
    scores = pr_metrics(svg)
    for name in CLASSES:
        assert f"{name} {scores[name]:.3f}" in svg
    assert f"{scores['mAP50']:.1%} mAP" in svg
    assert "mAP50_95" not in scores and pr_metrics(None) == {}


def test_real_dashboard_session(monkeypatch):
    monkeypatch.delenv("STEEL_MODEL", raising=False)
    monkeypatch.delenv("STEEL_PREVIEW", raising=False)
    if not all(name in available_models() for name in RUNS):
        pytest.skip("Four local experiment checkpoints required")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    assert next(s for s in at.selectbox if s.label == "Model selection").value == "Run 02"
    button(at, "Run Inspection").click().run()
    assert not at.exception and not at.error
    original = at.session_state["inspection"][1]
    assert original["Detection count"] > 0
    assert len(at.session_state["history"]) == 1
    next(r for r in at.radio if r.label == "Comparison image size").set_value("Training image size").run()
    button(at, "Compare Models").click().run()
    results, errors = at.session_state["comparison"]
    assert not errors and len(results) == 4 and not at.exception
    for row, peaks, preview in results:
        args = read(ROOT / "experiments" / RUNS[row["Model name"]] / "args.yaml")
        assert row["Image size"] == args["imgsz"]
        assert row["Image filename"] == original["Image filename"]
        assert row["Total detections"] == sum(row[f"{c} count"] for c in CLASSES)
        for cls in CLASSES:
            if not row[f"{cls} count"]:
                assert row[f"{cls} max confidence"] == "Not Detected"
    assert at.session_state["inspection"][1]["Inspection ID"] == original["Inspection ID"]
    next(s for s in at.slider if s.label == "Confidence threshold").set_value(1.0).run()
    button(at, "Run Inspection").click().run()
    assert at.session_state["inspection"][1]["Status"] == "NO DEFECT DETECTED"
    assert len(at.session_state["history"]) == 2 and not at.exception
    button(at, "Clear history").click().run()
    assert not at.session_state["history"] and not at.exception


def test_samples_cover_classes_and_mixed_labels():
    version = read("reports/prepared_dataset_summary.json")["fingerprint"]
    split = Path("experiments/prepared") / version / "train"
    samples = sample_images(split if split.is_dir() else Path("dataset/train"))
    assert set(samples) == {*CLASSES, "Multiple classes"}
    assert len(samples["Multiple classes"][1]) > 1
    assert all(path.is_file() for path, _ in samples.values())


def test_oversize_upload_rejected_before_decode():
    from src.predict import read_image

    source = io.BytesIO(png(Image.new("RGB", (16, 16))))
    with pytest.raises(Image.DecompressionBombError):
        read_image(source, max_pixels=128)


def test_empty_install_still_opens_dashboard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert button(at, "Run Inspection").disabled and button(at, "Compare Models").disabled
    assert any("No local checkpoints" in w.value for w in at.warning)


def test_cuda_memory_error_releases_model(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import torch
    from src import model_manager

    model = Mock()
    model.predictor = object()
    monkeypatch.setattr(model_manager, "_load", lambda *_: model)

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(model_manager, "predict", out_of_memory)
    clear = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", clear)
    with pytest.raises(RuntimeError, match="smaller image size or CPU"):
        model_manager.infer(Path(__file__), None, {"Device": "CUDA", "Classes": CLASSES,
                            "Confidence threshold": .25, "Image size": 640}, warmup=True)
    model.cpu.assert_called_once()
    assert model.predictor is None
    clear.assert_called_once()
