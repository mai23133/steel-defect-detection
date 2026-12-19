import argparse
import hashlib
import json
from pathlib import Path

from .common import config, save
from .train import training_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data, fingerprint = training_data()
    if not config(data).get(args.split):
        parser.error(f"Dataset has no {args.split} split")
    if not args.weights.is_file():
        parser.error("Missing trained weights")
    if args.split == "test":
        selection = json.loads(Path("models/selection.json").read_text())
        if (
            selection["fingerprint"] != fingerprint
            or selection["sha256"]
            != hashlib.sha256(args.weights.read_bytes()).hexdigest()
        ):
            parser.error(
                "Test requires the checkpoint selected on validation for this dataset"
            )
    from ultralytics import YOLO

    model = YOLO(args.weights)
    m = model.val(
        data=data,
        split=args.split,
        device=args.device,
        plots=True,
        project=str(Path("reports/figures").resolve()),
        name=args.split,
    )
    box = m.box
    ap = dict.fromkeys(model.names.values())
    for idx, score in zip(box.ap_class_index, box.ap):
        ap[model.names[int(idx)]] = float(score)
    save(
        "reports/evaluation.json",
        dict(
            split=args.split,
            weights=str(args.weights),
            fingerprint=fingerprint,
            precision=box.mp,
            recall=box.mr,
            mAP50=box.map50,
            mAP50_95=box.map,
            per_class_AP=ap,
            inference_ms_per_image=m.speed["inference"],
            bytes=args.weights.stat().st_size,
            figures=str(m.save_dir),
            confusion_matrix=m.confusion_matrix.matrix.tolist(),
        ),
    )


if __name__ == "__main__":
    main()
