"""Read-only adapters for training logs, structured reports and SVG legends."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from .model_manager import CLASSES

METRICS = {"Precision": "metrics/precision(B)", "Recall": "metrics/recall(B)",
           "mAP50": "metrics/mAP50(B)", "mAP50-95": "metrics/mAP50-95(B)"}
CURVES = {"Training box loss": "train/box_loss", "Validation box loss": "val/box_loss",
          "Training classification loss": "train/cls_loss", "Validation classification loss": "val/cls_loss",
          **METRICS}


def stamp(path):
    return path.stat().st_mtime_ns if path.is_file() else None


@st.cache_data(show_spinner=False)
def _read(path, modified):
    if modified is None:
        return None
    if path.suffix == ".csv":
        frame = pd.read_csv(path, skipinitialspace=True)
        frame.columns = frame.columns.str.strip()
        return frame.apply(pd.to_numeric, errors="coerce")
    if path.suffix == ".yaml":
        return yaml.safe_load(path.read_text())
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return path.read_text()


def read(path):
    path = Path(path)
    return _read(path, stamp(path))


def training_row(name, directory):
    args = read(directory / "args.yaml") or {}
    df = read(directory / "results.csv")
    mapping = {"Model architecture": "model", "Training image size": "imgsz", "Learning rate": "lr0",
               "Batch size": "batch", "Optimizer": "optimizer", "Configured epochs": "epochs"}
    row = {"Model name": name, **{k: args.get(v) for k, v in mapping.items()}}
    if row["Model architecture"]:
        row["Model architecture"] = Path(row["Model architecture"]).stem
    required = ["epoch", METRICS["mAP50-95"]]
    ranked = (df.dropna(subset=required) if df is not None and set(required) <= set(df)
              else pd.DataFrame())
    best = ranked.loc[ranked[METRICS["mAP50-95"]].idxmax()] if not ranked.empty else {}
    row.update({"Actual epochs": df["epoch"].nunique() if df is not None and "epoch" in df else None,
                "Best epoch": best.get("epoch"), **{k: best.get(v) for k, v in METRICS.items()}})
    return row, df


def pr_metrics(svg):
    if not svg:
        return {}
    result = {}
    for node in ET.fromstring(svg).findall(".//{*}text"):
        label = "".join(node.itertext()).strip()
        match = re.fullmatch(r"(\w+)\s+(\d+(?:\.\d+)?)", label)
        if match and match[1] in CLASSES:
            result[match[1]] = float(match[2])
        mean = re.search(r"(\d+(?:\.\d+)?)%\s+mAP50\b", label)
        if mean:
            result["mAP50"] = float(mean[1]) / 100
    return result


def operating_point(svg):
    """Read the average operating point printed in Ultralytics confidence-curve subtitles."""
    if svg:
        for node in ET.fromstring(svg).findall(".//{*}text"):
            match = re.match(r"(\d+(?:\.\d+)?)% at (\d+(?:\.\d+)?)\b", "".join(node.itertext()))
            if match:
                return f"{match[1]}% at confidence {match[2]}"
    return "N/A"
