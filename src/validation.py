"""Comparable validation of each run's saved best detector."""

from hashlib import sha256
from importlib.metadata import version


def protocol(cfg):
    return dict(
        split="val",
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=cfg["device"],
        rect=True,
        conf=0.001,
        iou=0.7,
        augment=False,
        quantize=None,
    )


def validate_best(best, data, cfg, directory):
    from ultralytics import YOLO

    settings = protocol(cfg)
    model = YOLO(best)
    metrics = model.val(
        data=str(data), project=str(directory), name="validation", **settings
    )
    box = metrics.box
    per_class = {}
    for i, cls in enumerate(box.ap_class_index):
        precision, recall, ap50, ap = map(float, box.class_result(i))
        per_class[model.names[int(cls)]] = dict(
            instances=int(metrics.nt_per_class[cls]),
            precision=precision,
            recall=recall,
            AP50=ap50,
            AP50_95=ap,
        )
    return dict(
        settings=settings,
        ultralytics=version("ultralytics"),
        checkpoint_sha256=sha256(best.read_bytes()).hexdigest(),
        precision=float(box.mp),
        recall=float(box.mr),
        mAP50=float(box.map50),
        mAP50_95=float(box.map),
        per_class=per_class,
    )
