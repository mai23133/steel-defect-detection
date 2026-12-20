"""Inspection records, bounded session history and downloadable formats."""
import base64
import csv
import io
import json
import zipfile
from datetime import datetime
from uuid import uuid4

from .image_utils import crop_defect, png

MAX_HISTORY = 20
MAX_HISTORY_BYTES = 32 * 1024**2


def record(filename, image, config, result):
    rows = []
    for i, box in enumerate(result["detections"], 1):
        review = box["confidence"] < config["Review threshold"]
        rows.append(box | {"Defect ID": i, "Width": box["x2"] - box["x1"],
                           "Height": box["y2"] - box["y1"],
                           "Review status": "Review required" if review else "Defect detected"})
    status = "NO DEFECT DETECTED"
    if rows:
        status = ("DEFECT DETECTED" if any(r["Review status"] == "Defect detected" for r in rows)
                  else "REVIEW REQUIRED")
    return {"Inspection ID": uuid4().hex, "Date and time": datetime.now().astimezone().isoformat(),
            "Image filename": filename, **config, "Resolution": f"{image.width} × {image.height}",
            "Status": status, "Detection count": len(rows),
            "Detected classes": sorted({r["class_name"] for r in rows}),
            "Inference ms": result["inference_ms"], "Detection details": rows}


def detail_table(rows):
    return [{"Defect ID": r["Defect ID"], "Class name": r["class_name"],
             "Confidence (%)": r["confidence"] * 100,
             **{k.upper(): r[k] for k in ("x1", "y1", "x2", "y2")},
             **{k: r[k] for k in ("Width", "Height", "Review status")}} for r in rows]


def remember(history, entry, preview):
    history.insert(0, (entry, preview))
    del history[MAX_HISTORY:]
    while history and sum(len(im) for _, im in history) > MAX_HISTORY_BYTES:
        history.pop()


def csv_bytes(rows):
    output = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(output, fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    return output.getvalue().encode("utf-8-sig")


def detection_csv(entry):
    meta = {k: v for k, v in entry.items() if k != "Detection details"}
    return csv_bytes([meta | row for row in detail_table(entry["Detection details"])] or [meta])


def crops_zip(image, entry, framed):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("inspection.json", json.dumps(entry, indent=2))
        for row in entry["Detection details"]:
            crop = crop_defect(image, row, framed)
            archive.writestr(f"{row['Defect ID']}_{row['class_name']}.png", png(crop))
    return output.getvalue()


def history_export(history):
    return [entry | {"Result image (PNG base64)": base64.b64encode(img).decode()}
            for entry, img in history]
