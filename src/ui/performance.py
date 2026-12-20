from numbers import Real
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.model_manager import CLASSES, RUNS
from src.performance import CURVES, METRICS, operating_point, pr_metrics, read, training_row

FIGURES = {"Confusion matrix": "confusion_matrix.svg",
           "Normalized confusion matrix": "confusion_matrix_normalized.svg",
           "Precision–recall curve": "BoxPR_curve.svg", "F1–confidence curve": "BoxF1_curve.svg"}


def table(rows):
    def display(value):
        if pd.isna(value):
            return "N/A"
        return f"{value:.6g}" if isinstance(value, Real) else str(value)

    st.dataframe([{k: display(v) for k, v in row.items()} for row in rows],
                 hide_index=True, width="stretch")


def evaluation(directory, numeric, key):
    plots = pr_metrics(read(directory / "BoxPR_curve.svg"))
    keys = ("precision", "recall", "mAP50", "mAP50_95")
    table([{name: numeric.get(k, plots.get(k)) for name, k in zip(METRICS, keys)}])
    classes = numeric.get("per_class", {})
    table([{"Class": c, "AP50": classes.get(c, {}).get("AP50", plots.get(c)),
            "Recall": classes.get(c, {}).get("recall")} for c in CLASSES])
    st.caption("Curve operating points · " + " · ".join(
        f"{metric}: {operating_point(read(directory / filename))}"
        for metric, filename in [("F1", "BoxF1_curve.svg"), ("Precision", "BoxP_curve.svg"),
                                 ("Recall", "BoxR_curve.svg")]
    ))
    st.caption(f"Source · {directory} · SVG legend values use the precision printed on the plot.")
    plot = st.selectbox("Evaluation figure", list(FIGURES), key=key)
    svg = read(directory / FIGURES[plot])
    if svg:
        st.image(svg, width=640)
    else:
        st.info(f"{plot} · N/A")


def render():
    st.subheader("Training validation")
    st.caption("Ranked by validation mAP50-95 at the best logged epoch. All four metrics come from that epoch.")
    rows, frames = [], []
    for name, run in RUNS.items():
        row, frame = training_row(name, Path("experiments") / run)
        rows.append(row)
        if frame is not None:
            frames.append(frame.assign(Run=name))
    table(sorted(rows, key=lambda r: r.get("mAP50-95") or 0, reverse=True))
    curve = st.selectbox("Training curve", CURVES.keys())
    if frames:
        data = pd.concat(frames)
        if CURVES[curve] in data and "epoch" in data:
            chart = px.line(data, x="epoch", y=CURVES[curve], color="Run", labels={"epoch": "Epoch", CURVES[curve]: curve})
            st.plotly_chart(chart, width="stretch")
        else:
            st.info("Training curve · N/A")
    else:
        st.info("Training curves · N/A")
    st.subheader("Standalone validation")
    base = Path("experiments/evaluation")
    dirs = sorted(d for d in base.glob("*") if d.is_dir() and d.name != "final_test")
    if dirs:
        directory = st.selectbox("Validation run and image size", dirs, format_func=lambda d: d.name)
        numeric = {}
        if directory.name == "baseline_640":
            numeric = (read("reports/baseline_metrics.json") or {}).get("validation", {})
            if numeric:
                st.caption("Full-precision baseline metrics and class recall · reports/baseline_metrics.json")
        evaluation(directory, numeric, "val_figure")
    else:
        st.info("Standalone validation · N/A")
    st.subheader("Final test")
    st.caption("Checkpoint identity unverified. This result is excluded from run rankings.")
    evaluation(base / "final_test", {}, "test_figure")
