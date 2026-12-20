import io
import math

from PIL import ImageDraw, ImageFont, PngImagePlugin

from .model_manager import CLASSES

COLORS = ("#1763d2", "#00785e", "#bb4900")


def draw_boxes(image, rows, boxes=True, confidence=True):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    width = max(1, round(max(image.size) / 500))
    font = ImageFont.load_default(size=max(12, width * 7))
    for row in rows:
        x, y, right, bottom = (row[k] for k in ("x1", "y1", "x2", "y2"))
        color = COLORS[row["class_id"]]
        if boxes:
            draw.rectangle((x, y, right, bottom), outline=color, width=width)
        if boxes or confidence:
            label = f"#{row['Defect ID']} {row['class_name']}"
            if confidence:
                label += f" {row['confidence']:.1%}"
            w = int(draw.textlength(label, font=font)) + 6
            h = font.size + 6
            lx = max(0, min(x, image.width - w))
            ly = max(0, y - h) if y >= h else min(bottom, max(0, image.height - h))
            draw.rectangle((lx, ly, lx + w, ly + h), fill=color)
            draw.text((lx + 3, ly + 1), label, fill="white", font=font)
    return image


def crop_defect(image, row, framed=False):
    x, y, right, bottom = (row[k] for k in ("x1", "y1", "x2", "y2"))
    # A shared context margin keeps a one-pixel weld readable in either orientation.
    pad = max(8, math.ceil(max(right - x, bottom - y) * 0.12))
    left, top = max(0, math.floor(x) - pad), max(0, math.floor(y) - pad)
    crop = image.crop((left, top, min(image.width, math.ceil(right) + pad),
                       min(image.height, math.ceil(bottom) + pad)))
    if framed:
        ImageDraw.Draw(crop).rectangle((x-left, y-top, right-left, bottom-top),
                                       outline=COLORS[row["class_id"]], width=1)
    return crop


def png(image, metadata=None):
    buffer = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata:
        info.add_text("Inspection", metadata)
    image.save(buffer, "PNG", pnginfo=info)
    return buffer.getvalue()


def sample_images(split):
    """One labeled example per class and one multi-class example, from one train split."""
    labels = split / "labels"
    found = {}
    for label in sorted(labels.rglob("*.txt")):
        ids = {line.split()[0] for line in label.read_text().splitlines() if line.strip()}
        names = [name for i, name in enumerate(CLASSES) if str(i) in ids]
        if not names:
            continue
        group = names[0] if len(names) == 1 else "Multiple classes"
        if group in found:
            continue
        stem = split / "images" / label.relative_to(labels).with_suffix("")
        image = next((p for p in stem.parent.glob(stem.name + ".*")
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
        if image:
            found[group] = (image, names)
        if len(found) == len(CLASSES) + 1:
            break
    return found
