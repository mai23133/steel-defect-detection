import argparse
from pathlib import Path

from .common import config, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--format", choices=["onnx"], default="onnx")
    args = parser.parse_args()
    if args.weights.resolve() != Path("models/best.pt").resolve():
        parser.error("Select the best checkpoint with src.tune first")
    from hashlib import sha256

    selection = config("models/selection.json")
    if sha256(args.weights.read_bytes()).hexdigest() != selection["sha256"]:
        parser.error("Checkpoint does not match selection")
    from ultralytics import YOLO
    from .validate_dataset import EXT

    model = YOLO(args.weights)
    from .train import training_data

    data, fingerprint = training_data()
    if fingerprint != selection["fingerprint"]:
        parser.error("Prepared dataset differs from selected experiment")
    folder = Path(config(data)["val"])
    image = next(p for p in sorted(folder.rglob("*")) if p.suffix.lower() in EXT)
    model.predict(image, device="cpu")
    out = model.export(format=args.format, device="cpu", simplify=False)
    YOLO(out, task="detect").predict(image, device="cpu")
    save(
        "models/export.json", selection | dict(onnx=str(out), verified_image=image.name)
    )


if __name__ == "__main__":
    main()
