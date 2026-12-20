import json
from pathlib import Path

import streamlit as st
from PIL import Image

from src.image_utils import crop_defect, draw_boxes, png, sample_images
from src.inspection import crops_zip, detection_csv, detail_table, record, remember
from src.model_manager import CLASSES, infer
from src.performance import read
from src.predict import read_image


@st.cache_data(show_spinner=False)
def gallery(split):
    return sample_images(split)


def source():
    mode = st.radio("Image source", ["Sample Images", "Upload Image", "Camera"], horizontal=True)
    if mode == "Sample Images":
        version = (read("reports/prepared_dataset_summary.json") or {}).get("fingerprint", "")
        split = Path("experiments/prepared") / version / "train"
        if not split.is_dir():
            split = Path("dataset/train")
        samples = gallery(split)
        if not samples:
            st.info("No labeled samples available. Upload an inspection image.")
            return None
        keys = sorted(samples, key=lambda k: (k != "Multiple classes", k))
        chosen = st.session_state.get("sample", keys[0])
        if chosen not in samples:
            chosen = keys[0]
        for col, key in zip(st.columns(len(keys)), keys):
            path, names = samples[key]
            with Image.open(path) as thumb:
                thumb.thumbnail((280, 96))
                col.image(thumb, width="content")
            if col.button(key.replace("_", " ").title(), key=f"sample_{key}", width="stretch",
                          on_click=select_sample, args=(key,), type="primary" if key == chosen else "secondary"):
                chosen = key
        path, names = samples[chosen]
        st.caption(f"Training sample · {', '.join(names)} · {path.name}")
        return path.name, read_image(path)
    file = (st.file_uploader("Inspection image", type=["jpg", "jpeg", "png"])
            if mode == "Upload Image" else st.camera_input("Capture surface"))
    if file:
        file.seek(0)
        return file.name, read_image(file, max_pixels=20_000_000)
    return None


def select_sample(key):
    st.session_state.sample = key


def result_view(image, entry, annotated):
    rows = entry["Detection details"]
    st.markdown(f"**{entry['Status']}**")
    st.caption("Prototype review settings. Industrial acceptance requires a separate inspection standard.")
    st.caption(f"{entry['Image filename']} · {entry['Model name']} · {entry['Device']} · "
               f"{entry['Image size']} px · detection ≥ {entry['Confidence threshold']:.2f} · "
               f"review ≥ {entry['Review threshold']:.2f} · classes: {', '.join(entry['Classes'])}")
    cols = st.columns(4)
    cols[0].metric("Total detected defects", len(rows))
    for col, cls in zip(cols[1:], CLASSES):
        col.metric(cls.replace("_", " ").title(), sum(r["class_name"] == cls for r in rows))
    for col, (label, value) in zip(st.columns(3), [
            ("Inference time", f"{entry['Inference ms']:.1f} ms"), ("Image resolution", entry["Resolution"]),
            ("Selected model", entry["Model name"])]):
        col.metric(label, value)
    left, right = st.columns(2)
    left.image(image, caption="Original image", width="stretch")
    right.image(annotated, caption="Detection result", width="stretch")
    st.subheader("Detection details")
    if rows:
        st.dataframe(detail_table(rows), hide_index=True, width="stretch")
    else:
        st.info("No detections at the recorded threshold and class filter.")
    review = [r for r in rows if r["Review status"] == "Review required"]
    if review:
        st.warning("Review required · " + ", ".join(f"#{r['Defect ID']} {r['class_name']} ({r['confidence']:.1%})" for r in review))
    return rows


def render(models, config, boxes, confidence):
    try:
        selected = source()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(str(exc))
        selected = None
    model = config["Model name"]
    if st.button("Run Inspection", type="primary", disabled=not (selected and model and config["Classes"])):
        filename, image = selected
        try:
            with st.spinner("Inspecting steel surface…"):
                prediction = infer(models[model], image, config)
                entry = record(filename, image, config, prediction)
                result = draw_boxes(image, entry["Detection details"], boxes, confidence)
                preview = result.copy()
                preview.thumbnail((1280, 1280))
                remember(st.session_state.history, entry, png(preview))
                st.session_state.inspection = (image, entry)
        except Exception as exc:
            st.error(f"Inspection failed · {exc}")
    if "inspection" not in st.session_state:
        if selected:
            st.image(selected[1], caption="Original image", width=550)
        st.info("Run an inspection to view detections, measurements and defect crops.")
        return selected
    image, entry = st.session_state.inspection
    st.subheader("Last completed inspection")
    annotated = draw_boxes(image, entry["Detection details"], boxes, confidence)
    rows = result_view(image, entry, annotated)
    meta = json.dumps(entry, indent=2)
    framed = False
    if rows:
        st.subheader("Defect zoom")
        row = st.selectbox("Detected defect", rows, format_func=lambda r: f"#{r['Defect ID']} · {r['class_name']}")
        framed = st.toggle("Show box on crop")
        crop = crop_defect(image, row, framed)
        st.image(crop, width=min(900, max(280, crop.width)), caption=f"{row['class_name']} · {row['confidence']:.2%} · "
                 f"box {row['Width']:.1f} × {row['Height']:.1f} px")
        st.download_button("Download selected crop", png(crop, meta), f"defect_{row['Defect ID']}.png", "image/png")
    st.subheader("Export inspection")
    cols = st.columns(4)
    cols[0].download_button("Annotated PNG", lambda: png(annotated, meta), "inspection.png", "image/png")
    cols[1].download_button("Defect crops ZIP", lambda: crops_zip(image, entry, framed), "defects.zip", "application/zip", disabled=not rows)
    cols[2].download_button("Detection JSON", meta, "detections.json", "application/json")
    cols[3].download_button("Detection CSV", detection_csv(entry), "detections.csv", "text/csv")
    return selected
