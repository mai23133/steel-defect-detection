import argparse
import logging
from pathlib import Path

from .common import config, save
from .validate_dataset import audit


def training_data():
    from .prepare_dataset import prepare

    path = prepare(audit())
    return str(path), path.parent.name


def train(cfg, data, fingerprint):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    if str(cfg["device"]) != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable: run src.check_environment or explicitly use --device cpu"
        )
    run = Path(cfg["project"]).resolve() / cfg["name"]
    run.mkdir(parents=True, exist_ok=False)
    save(run / "config.json", cfg)
    model = YOLO(cfg["model"])

    def verify_batch(trainer):
        if trainer.args.batch != cfg["batch"]:
            raise RuntimeError(
                "CUDA out of memory: automatic batch change would invalidate this run"
            )

    model.add_callback("on_train_epoch_start", verify_batch)
    handler = logging.FileHandler(run / "training.log")
    LOGGER.addHandler(handler)
    try:
        model.train(**(cfg | dict(data=data, project=str(run.parent), exist_ok=True)))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "CUDA OOM: retry with --batch 2 or --batch 1 and a new --name"
            ) from exc
        raise
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
    best = run / "weights/best.pt"
    if not (run / "weights/last.pt").is_file():
        raise FileNotFoundError("Missing last.pt")
    metrics = YOLO(best).val(
        data=data,
        split="val",
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        device=cfg["device"],
        project=str(run),
        name="validation",
    )
    result = dict(
        config=cfg,
        fingerprint=fingerprint,
        weights=str(best),
        val_map=float(metrics.box.map),
    )
    save(run / "completed.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    for key in ("model", "epochs", "imgsz", "batch", "device", "name"):
        parser.add_argument(
            "--" + key, type=int if key in ("epochs", "imgsz", "batch") else str
        )
    args = vars(parser.parse_args())
    cfg = config(args.pop("config"))
    cfg.update({k: v for k, v in args.items() if v is not None})
    if str(cfg["device"]).isdigit():
        cfg["device"] = int(cfg["device"])
    train(cfg, *training_data())
