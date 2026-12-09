import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "inputs/prepared"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
FIGURES = ROOT / "figures"


def read_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    args = parser.parse_args()
    return json.loads(args.config.read_text(encoding="utf-8"))


def save_png(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".png.part")
    image.save(temp, format="PNG")
    temp.replace(path)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_prepared():
    image = Image.open(PREPARED / "source.png").convert("RGB")
    info = json.loads((PREPARED / "preprocess.json").read_text(encoding="utf-8"))
    if list(image.size) != info["model_size"]:
        raise ValueError("Unexpected prepared image dimensions.")
    return image, tuple(info["crop"])


def benchmark(infer, repeats):
    import torch

    infer()
    timings, peaks = [], []
    result = None
    for _ in range(repeats):
        result = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = infer()
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
        peaks.append(torch.cuda.max_memory_allocated() / 1024**2)
    return result, {
        "time_ms": timings,
        "median_ms": statistics.median(timings),
        "peak_allocated_mib": max(peaks),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
