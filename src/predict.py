import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_model(weights="models/best.pt"):
    path = Path(weights)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing local model: {path}")
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


def read_image(source):
    """NumPy inputs use RGB uint8 (H,W,3)."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("Expected RGB uint8 array")
        source = Image.fromarray(source)
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    try:
        with Image.open(source) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    except (ValueError, OSError, TypeError, AttributeError) as exc:
        raise ValueError("อ่านรูปภาพไม่ได้") from exc


def predict(model, source, confidence=0.25, device="cpu"):
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be in [0,1]")
    image = read_image(source)
    start = time.perf_counter()
    result = model.predict(image, conf=confidence, device=device, verbose=False)[0]
    elapsed = (time.perf_counter() - start) * 1000
    detections = []
    for box in result.boxes:
        cls = int(box.cls.item())
        detections.append(
            dict(
                class_id=cls,
                class_name=result.names[cls],
                confidence=float(box.conf.item()),
                **dict(zip(("x1", "y1", "x2", "y2"), box.xyxy[0].tolist())),
            )
        )
    return dict(
        detections=detections,
        count=len(detections),
        inference_ms=elapsed,
        annotated=Image.fromarray(result.plot()[:, :, ::-1]),
    )
