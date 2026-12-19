import io
import json
import os
from pathlib import Path

import streamlit as st
import torch

from src.predict import load_model, predict, read_image

st.set_page_config(page_title="Steel Surface Inspection System", layout="wide")
st.title("Steel Surface Inspection System")
preview = os.environ.get("STEEL_PREVIEW") == "1"
weights = Path("models/best.pt")
baseline = os.environ.get("STEEL_MODEL") == "baseline"
if baseline:
    weights = Path("experiments/baseline/weights/best.pt")
    st.info("Baseline · YOLO26n · 50 epochs · ใช้พัฒนาเว็บระหว่างรอผล tuning")
elif preview:
    weights = Path("experiments/smoke_grouped_v2/weights/best.pt")
    st.info("โหมดทดลองบน CPU · ใช้ smoke model ที่เทรนเพียง 1 epoch สำหรับลองขั้นตอนตรวจภาพ")


@st.cache_resource
def cached_model(path, modified):
    # Timestamp invalidates the cache when a new checkpoint is selected.
    return load_model(path)


if not weights.exists():
    st.warning(f"ยังไม่มี {weights} สำหรับตรวจภาพ")
    st.stop()
with st.sidebar:
    st.header("Inspection settings")
    device = st.selectbox(
        "Device", ["cpu", "0"] if not preview and torch.cuda.is_available() else ["cpu"]
    )
    confidence = st.slider("Confidence threshold", 0.0, 1.0, 0.25)
    st.write(str(weights), f"{weights.stat().st_size / 2**20:.1f} MiB")
    if not baseline and not preview and Path("models/selection.json").is_file():
        st.caption(
            "Experiment · "
            + json.loads(Path("models/selection.json").read_text())["config"]["name"]
        )
mode = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
source = (
    st.file_uploader("Inspection image", type=["jpg", "jpeg", "png"])
    if mode == "Upload"
    else st.camera_input("Capture surface")
)
if source:
    try:
        image = read_image(source)
        result = predict(
            cached_model(str(weights), weights.stat().st_mtime_ns),
            image,
            confidence,
            device,
        )
    except Exception as exc:
        st.error(f"Inspection failed · {exc}")
        st.stop()
    left, right = st.columns(2)
    left.image(image, caption="Original image")
    right.image(result["annotated"], caption="Detection result")
    st.subheader("DEFECT DETECTED" if result["count"] else "NO DEFECT DETECTED")
    st.caption("ผลขึ้นกับภาพและ confidence threshold ต้องประเมินมาตรฐานชิ้นงานแยกต่างหาก")
    a, b = st.columns(2)
    a.metric("Defects", result["count"])
    b.metric("Inference time", f"{result['inference_ms']:.1f} ms")
    st.dataframe(result["detections"])
    buf = io.BytesIO()
    result["annotated"].save(buf, format="PNG")
    st.download_button(
        "Download annotated image", buf.getvalue(), "inspection.png", "image/png"
    )
    st.download_button(
        "Download detections",
        json.dumps(result["detections"]),
        "detections.json",
        "application/json",
    )
