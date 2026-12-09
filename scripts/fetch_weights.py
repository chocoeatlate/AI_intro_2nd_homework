"""Fetch or verify the pinned CycleGAN and Stable Diffusion weights."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs/weights.sha256"
SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CYCLEGAN_URL = "https://efrosgans.eecs.berkeley.edu/cyclegan/pretrained_models"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, path, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        request = Request(url, headers={"User-Agent": "AI_intro_2nd_homework/1"})
        with urlopen(request, timeout=90) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, 1024**2)
        if sha256(partial) != expected:
            raise ValueError(f"SHA-256 mismatch after download: {path.name}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check local files without network access")
    parser.add_argument("--sd-endpoint", default="https://huggingface.co",
                        help="Base URL serving the same pinned Hugging Face revision")
    args = parser.parse_args()

    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    revision = config["diffusion"]["revision"]
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = ROOT / name
        if path.is_file() and sha256(path) == expected:
            print(f"OK {name}", flush=True)
            continue
        if args.verify_only:
            raise SystemExit(f"Missing file or SHA-256 mismatch: {name}")
        if name.startswith("models/cyclegan/"):
            url = f"{CYCLEGAN_URL}/{path.name}"
        else:
            relative = path.relative_to(ROOT / "models/sd15").as_posix()
            url = f"{args.sd_endpoint.rstrip('/')}/{SD_REPO}/resolve/{revision}/{relative}"
        print(f"Downloading {name}", flush=True)
        fetch(url, path, expected)
        print(f"OK {name}", flush=True)


if __name__ == "__main__":
    main()
