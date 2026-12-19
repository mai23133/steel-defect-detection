import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from importlib.metadata import version

from .common import config, save
from .train import train, training_data
from .validation import protocol


def restore(marker, cfg, fingerprint, reference):
    # Resolve the checkpoint relative to the restored run directory. Older markers
    # contain the training machine's absolute path, which is historical metadata.
    record = json.loads(marker.read_text())
    best = marker.parent / "weights/best.pt"
    if record["config"] != cfg or record["fingerprint"] != fingerprint:
        raise ValueError(f"Incompatible config or prepared fingerprint in {marker}")
    validation = record.get("validation")
    if cfg["name"] == "baseline":
        validation = reference["validation"]
        if record["val_map"] != reference["original_val_map"]:
            raise ValueError("Imported baseline score differs from reference")
    if (
        not validation
        or validation["settings"] != protocol(cfg)
        or validation["ultralytics"] != version("ultralytics")
    ):
        raise ValueError(f"Incompatible validation protocol in {marker}")
    if hashlib.sha256(best.read_bytes()).hexdigest() != validation["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {best}")
    return record | dict(
        weights=str(best), validation=validation, val_map=validation["mAP50_95"]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--run", action="append", help="Repeat to select several names")
    parser.add_argument("--device")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify artifacts and print pending runs without training",
    )
    args = parser.parse_args()
    spec = config(args.config)
    names = args.run or spec["runs"]
    if set(names) - spec["runs"].keys():
        parser.error("Unknown run")
    data, fingerprint = training_data()
    reference = json.loads(Path(spec["baseline_reference"]).read_text())
    if reference["fingerprint"] != fingerprint:
        raise ValueError(
            "Prepared fingerprint differs from baseline; restore the original dataset export"
        )
    results = []
    for name, changes in spec["runs"].items():
        cfg = (
            config(spec["baseline"])
            | spec.get("shared", {})
            | changes
            | dict(name=name)
        )
        if args.device:
            cfg["device"] = int(args.device) if args.device.isdigit() else args.device
        marker = Path(cfg["project"]) / name / "completed.json"
        if (
            protocol(cfg) != reference["validation"]["settings"]
            or version("ultralytics") != reference["validation"]["ultralytics"]
        ):
            raise ValueError(
                f"{name} must use the baseline validation settings and Ultralytics version"
            )
        if marker.exists():
            results.append(restore(marker, cfg, fingerprint, reference))
            print(f"{name}: reuse {marker}")
        elif name == "baseline":
            raise FileNotFoundError(
                "Missing tracked baseline artifacts. Restore experiments/baseline from this repository before tuning"
            )
        elif marker.parent.exists():
            raise ValueError(f"Incomplete existing run: {marker.parent}")
        elif name in names:
            if args.check_only:
                print(f"{name}: pending")
            else:
                results.append(train(cfg, data, fingerprint))
    if args.check_only:
        print(f"Prepared fingerprint: {fingerprint}")
        return
    classes = list(reference["validation"]["per_class"])
    with open("reports/comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "epochs",
                "lr0",
                "model",
                "validation_mAP50-95",
                *[f"recall/{name}" for name in classes],
            ]
        )
        for row in results:
            c = row["config"]
            writer.writerow(
                [
                    c["name"],
                    c["epochs"],
                    c["lr0"],
                    c["model"],
                    row["val_map"],
                    *[
                        row["validation"]["per_class"][name]["recall"]
                        for name in classes
                    ],
                ]
            )
    from matplotlib import pyplot as plt

    plt.bar([r["config"]["name"] for r in results], [r["val_map"] for r in results])
    plt.ylabel("Validation mAP50-95")
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("reports/figures/comparison.png")
    winner = max(results, key=lambda r: r["val_map"])
    shutil.copy2(winner["weights"], "models/best.pt")
    save(
        "models/selection.json",
        winner
        | dict(
            reason="Highest validation mAP50-95 among completed runs",
            candidates=[r["config"]["name"] for r in results],
            sha256=hashlib.sha256(Path("models/best.pt").read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    main()
