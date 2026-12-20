from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.image_utils import draw_boxes
from src.inspection import csv_bytes
from src.model_manager import CLASSES, RUNS, infer
from src.performance import read


def compare_one(name, path, image, config, filename):
    prediction = infer(path, image, config, warmup=True)
    rows = prediction["detections"]
    row = config | {"Image filename": filename, "Total detections": len(rows),
                    "Inference ms": prediction["inference_ms"], "Model access ms": prediction["model_access_ms"],
                    "Model file size (MiB)": path.stat().st_size / 2**20}
    peaks = []
    for cls in CLASSES:
        scores = [r["confidence"] for r in rows if r["class_name"] == cls]
        row[f"{cls} count"] = len(scores)
        row[f"{cls} max confidence"] = max(scores) if scores else "Not Detected"
        if scores:
            peaks.append({"Model name": name, "Class": cls, "Confidence (%)": max(scores) * 100})
    boxes = [r | {"Defect ID": n} for n, r in enumerate(rows, 1)]
    preview = draw_boxes(image, boxes)
    preview.thumbnail((1000, 1000))
    return row, peaks, preview


def render(models, config, selected):
    st.subheader("Compare models on one image")
    st.caption("Uses the current Inspection input. Each model runs sequentially with one untimed warm-up. "
               "Model access includes cache lookup or loading. Inference includes preprocessing and postprocessing.")
    if selected:
        st.caption(f"Comparison input · {selected[0]}")
    available = [n for n in RUNS if n in models]
    names = st.multiselect("Comparison models", available, default=available)
    mode = st.radio("Comparison image size", ["Shared image size", "Training image size"], horizontal=True)
    if st.button("Compare Models", type="primary", disabled=not (names and selected and config["Classes"])):
        filename, image = selected
        results, errors = [], []
        with st.spinner("Warming up and comparing models…"):
            for name in names:
                try:
                    options = config | {"Model name": name, "Checkpoint": str(models[name])}
                    if mode == "Training image size":
                        args = read(Path("experiments") / RUNS[name] / "args.yaml") or {}
                        options["Image size"] = int(args["imgsz"])
                    results.append(compare_one(name, models[name], image, options, filename))
                except Exception as exc:
                    errors.append(f"{name} · {exc}")
        st.session_state.comparison = results, errors
    results, errors = st.session_state.get("comparison", ([], []))
    for error in errors:
        st.error(error)
    if not results:
        st.info("Choose an input and models, then run the comparison.")
        return
    first = results[0][0]
    st.caption(f"Recorded comparison · {first['Image filename']} · {first['Device']} · "
               f"confidence ≥ {first['Confidence threshold']:.2f} · {', '.join(first['Classes'])}")
    for i, (row, _, image) in enumerate(results):
        if i % 2 == 0:
            cols = st.columns(2)
        cols[i % 2].image(image, width="stretch", caption=f"{row['Model name']} · {row['Image size']} px")
    rows = [row for row, _, _ in results]
    df = pd.DataFrame(rows)
    display = df[["Model name", "Image size", "Total detections", "Inference ms", "Model file size (MiB)",
                  *[field for c in CLASSES for field in (f"{c} count", f"{c} max confidence")],
                  "Model access ms"]].copy()
    for cls in CLASSES:
        field = f"{cls} max confidence"
        display[field] = display[field].map(lambda v: v if isinstance(v, str) else f"{v:.2%}")
    st.dataframe(display, hide_index=True, width="stretch")
    st.download_button("Comparison CSV", csv_bytes(rows), "model_comparison.csv", "text/csv")
    peaks = [peak for _, group, _ in results for peak in group]
    st.subheader("Confidence by class")
    if peaks:
        st.plotly_chart(px.bar(peaks, x="Class", y="Confidence (%)", color="Model name", barmode="group",
                               range_y=[0, 100]), width="stretch")
    else:
        st.info("Not Detected · No class confidence values to plot.")
    for col, field in zip(st.columns(2), ["Inference ms", "Total detections"]):
        col.plotly_chart(px.bar(df, x="Model name", y=field, title=field), width="stretch")
    st.caption("Single-image confidence describes these detections. Use validation metrics in Model Performance to rank runs.")
