import os

import streamlit as st
import torch

from src.model_manager import CLASSES, RUNS, available_models, preferred
from src.performance import read
from src.ui import comparison, history, inspection, performance

os.environ["YOLO_OFFLINE"] = "true"
st.set_page_config(page_title="Steel Surface Inspection", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width: 1560px; padding-top: 2.7rem;}
.inspection-header {background:#102942; border-left:6px solid #458cff; border-radius:8px;
                    padding:1.3rem 1.8rem; margin-bottom:1rem;}
.inspection-header h1 {font-size:clamp(1.8rem,3vw,3rem); color:white; padding:0; line-height:1.25;}
.inspection-header p {color:#bed8fa; font-size:1rem; margin:0 0 .35rem;}
[data-testid="stMetric"] {background:#eff4fa; border-radius:6px; padding:12px 16px;}
[role="tab"] p {font-weight:600; font-size:1rem;}
</style>
<section class="inspection-header"><p>Industrial quality inspection</p><h1>Steel surface inspection</h1></section>
""")
models = available_models()
default = preferred(models)
with st.sidebar:
    st.header("Inspection settings")
    model = st.selectbox("Model selection", list(models), index=list(models).index(default) if default else None,
                         placeholder="No local checkpoint")
    if "Run 02" not in models:
        st.warning("Run 02 is unavailable. Select an installed checkpoint." if models else "No local checkpoints available.")
    missing = [name for name in RUNS if name not in models]
    if missing:
        st.caption("Unavailable · " + ", ".join(missing))
    if model == "Smoke preview":
        st.info("Smoke preview · development checkpoint")
    if model == "Selected checkpoint":
        selection = read("models/selection.json") or {}
        st.caption("Selected experiment · " + selection.get("config", {}).get("name", "N/A"))
    if model:
        st.caption(str(models[model]))
    threshold = st.slider("Confidence threshold", 0.01, 1.0, 0.25, 0.01)
    review = st.slider("Review threshold", 0.01, 1.0, 0.65, 0.01)
    size = st.selectbox("Image size (px)", [640, 960, 1280])
    devices = ["CPU", "CUDA"] if torch.cuda.is_available() and model != "Smoke preview" else ["CPU"]
    device = st.selectbox("Device", devices)
    if len(devices) == 1:
        st.caption("CPU mode · CUDA unavailable or disabled")
    classes = st.multiselect("Filter defect classes", CLASSES, default=CLASSES)
    boxes = st.toggle("Show bounding boxes", True)
    scores = st.toggle("Show confidence", True)

config = {"Model name": model, "Checkpoint": str(models[model]) if model else None,
          "Confidence threshold": threshold, "Review threshold": review, "Image size": size,
          "Device": device, "Classes": classes}
st.session_state.setdefault("history", [])
tabs = st.tabs(["Inspection", "Model Comparison", "Model Performance", "Inspection History"])
with tabs[0]:
    selected = inspection.render(models, config, boxes, scores)
with tabs[1]:
    comparison.render(models, config, selected)
with tabs[2]:
    performance.render()
with tabs[3]:
    history.render()
