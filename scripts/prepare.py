import hashlib

import numpy as np
from PIL import Image, ImageOps

from common import PREPARED, ROOT, read_config, save_json, save_png


def main():
    config = read_config()
    path = ROOT / config["input"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError("The original JPEG does not match the recorded SHA-256.")
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    width, height = image.size
    extra_x, extra_y = (-width) % 8, (-height) % 8
    left, top = extra_x // 2, extra_y // 2
    padded = np.pad(
        np.asarray(image), ((top, extra_y - top), (left, extra_x - left), (0, 0)),
        mode="edge",
    )
    prepared = Image.fromarray(padded)
    info = {
        "original": config["input"],
        "sha256": config["sha256"],
        "original_size": list(image.size),
        "model_size": list(prepared.size),
        "crop": [left, top, left + width, top + height],
    }
    save_png(prepared, PREPARED / "source.png")
    save_json(info, PREPARED / "preprocess.json")
    print(info, flush=True)


if __name__ == "__main__":
    main()
