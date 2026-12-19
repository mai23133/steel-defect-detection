import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from .common import config, save
from .train import train, training_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--run", action="append", help="Repeat to select several names")
    parser.add_argument("--device")
    args = parser.parse_args()
    spec = config(args.config)
    names = args.run or spec["runs"]
    if set(names) - spec["runs"].keys():
        parser.error("Unknown run")
    data, fingerprint = training_data()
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
        if marker.exists():
            record = json.loads(marker.read_text())
            if (
                record["config"] != cfg
                or record["fingerprint"] != fingerprint
                or not Path(record["weights"]).is_file()
            ):
                raise ValueError(
                    f"Existing {name} is incompatible; choose a fresh project directory"
                )
            results.append(record)
        elif name in names:
            results.append(train(cfg, data, fingerprint))
    with open("reports/comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "epochs", "lr0", "model", "validation_mAP50-95"])
        for row in results:
            c = row["config"]
            writer.writerow(
                [c["name"], c["epochs"], c["lr0"], c["model"], row["val_map"]]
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
