"""Local checkpoint discovery and serialized access to shared Ultralytics predictors."""
import gc
import os
from pathlib import Path
from threading import RLock
from time import perf_counter

import streamlit as st
import torch

from .predict import load_model, predict

RUNS = {"Baseline": "baseline", "Run 02": "run_02", "Run 03": "run_03", "Run 04": "run_04"}
CLASSES = ("crescent_gap", "punching_hole", "welding_line")
_LOCK = RLock()


def available_models(root=Path(".")):
    paths = {name: root / "experiments" / run / "weights/best.pt" for name, run in RUNS.items()}
    paths["Selected checkpoint"] = root / "models/best.pt"
    if os.getenv("STEEL_PREVIEW") == "1":
        paths["Smoke preview"] = root / "experiments/smoke_grouped_v2/weights/best.pt"
    return {name: path for name, path in paths.items() if path.is_file() and path.stat().st_size}


def preferred(models):
    target = "Run 02"
    if os.getenv("STEEL_MODEL") == "baseline":
        target = "Baseline"
    elif os.getenv("STEEL_PREVIEW") == "1":
        target = "Smoke preview"
    return target if target in models else next(iter(models), None)


@st.cache_resource(max_entries=6)
def _load(path, modified):
    return load_model(path)


def infer(path, image, config, warmup=False):
    device = config["Device"]
    options = dict(confidence=config["Confidence threshold"], imgsz=config["Image size"],
                   device="0" if device == "CUDA" else "cpu", annotate=False,
                   classes=[CLASSES.index(name) for name in config["Classes"]])
    with _LOCK:
        start = perf_counter()
        model = _load(str(path), path.stat().st_mtime_ns)
        acquire_ms = (perf_counter() - start) * 1000
        try:
            if warmup:
                predict(model, image, **options)
            result = predict(model, image, **options)
            result["model_access_ms"] = acquire_ms
            return result
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError("CUDA memory is full. Select a smaller image size or CPU and retry.") from None
        finally:
            if device == "CUDA":
                model.predictor = None
                model.cpu()
                gc.collect()
                torch.cuda.empty_cache()
