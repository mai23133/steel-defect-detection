import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PIL.Image import open as open_image


def load_model(weights="models/best.pt"):
    path = Path(weights)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing local model: {path}")
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


def read_image(source, *, max_pixels=None):
    """NumPy inputs use RGB uint8 (H,W,3)."""
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("Expected RGB uint8 array")
        source = Image.fromarray(source)
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    try:
        with open_image(source) as im:
            if max_pixels is not None and im.width * im.height > max_pixels:
                raise Image.DecompressionBombError(f"Image exceeds the {max_pixels:,} pixel inspection limit.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (ValueError, OSError, TypeError, AttributeError, ImportError) as exc:
        raise ValueError("Unable to read this image. Choose a JPEG or PNG file.") from exc


def predict(model, source, confidence=0.25, device="cpu", *, imgsz=None, classes=None, annotate=True):
    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be in [0,1]")
    image = read_image(source)
    options = {}
    if imgsz is not None:
        options["imgsz"] = imgsz
    if classes is not None:
        options["classes"] = classes
    import torch

    cuda = str(device) not in ("cpu", "mps") and torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = model.predict(image, conf=confidence, device=device, verbose=False, save=False, **options)[0]
    if cuda:
        torch.cuda.synchronize()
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
        annotated=Image.fromarray(result.plot()[:, :, ::-1]) if annotate else None,
    )
