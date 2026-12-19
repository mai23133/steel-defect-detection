import importlib.metadata as md
import platform
from pathlib import Path


def main():
    print(
        "Python",
        platform.python_version(),
        "Dataset",
        Path("dataset/data.yaml").resolve(),
        Path("dataset/data.yaml").is_file(),
    )
    for name in (
        "torch",
        "torchvision",
        "ultralytics",
        "streamlit",
        "PyYAML",
        "numpy",
        "Pillow",
        "matplotlib",
        "onnx",
        "onnxruntime",
        "pytest",
    ):
        try:
            print(name, md.version(name))
        except md.PackageNotFoundError:
            print(name, "missing")
    try:
        import torch

        print("CUDA build", torch.version.cuda, "available", torch.cuda.is_available())
        for i in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_properties(i)
            print(i, gpu.name, gpu.total_memory / 2**30, "GiB")
        if not torch.cuda.is_available():
            print(
                "CPU build" if not torch.version.cuda else "GPU unavailable to runtime",
                "ตรวจ nvidia-smi บน host และเลือก PyTorch wheel ให้ตรง driver หรือใช้ --device cpu",
            )
    except (ImportError, OSError) as exc:
        print("PyTorch import failed", exc, "ติดตั้ง PyTorch ใน .venv ตาม README")


if __name__ == "__main__":
    main()
