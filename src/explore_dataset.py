"""Plot the original audit and prepare an independent detection-only export."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle

from .common import config
from .validate_dataset import audit


from .prepare_dataset import prepare


def main():
    yaml_path = prepare(audit())
    r = config("reports/prepared_dataset_summary.json")
    for title, values in [
        ("class_distribution", r["boxes"]),
        ("split_distribution", {k: v["images"] for k, v in r["splits"].items()}),
    ]:
        fig, ax = plt.subplots()
        ax.bar(values.keys(), values.values())
        ax.set_ylabel(
            "Prepared detection boxes" if title.startswith("class") else "Images"
        )
        fig.savefig(f"reports/{title}.png")
        plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (path, boxes) in zip(axes.flat, r["samples"]):
        with Image.open(path) as im:
            ax.imshow(im, cmap="gray")
            for name, (x, y, w, h) in boxes:
                left, top = (x - w / 2) * im.width, (y - h / 2) * im.height
                ax.add_patch(
                    Rectangle(
                        (left, top),
                        w * im.width,
                        h * im.height,
                        fill=False,
                        color="orange",
                    )
                )
                ax.text(left, top, name, color="white", backgroundcolor="black")
    fig.tight_layout()
    fig.savefig("reports/sample_annotations.png")
    plt.close(fig)
    print(yaml_path)


if __name__ == "__main__":
    main()
