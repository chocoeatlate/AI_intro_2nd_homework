"""Generate the six PNG results and figures using one CUDA GPU."""

import argparse
import datetime
import os
import subprocess
import sys

from common import LOGS, OUTPUTS, ROOT
from fetch_weights import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", help="GPU index. Defaults to CUDA_VISIBLE_DEVICES or 0.")
    args = parser.parse_args()

    runtime = ROOT / "runtime"
    cache = runtime / "cache"
    temp = runtime / "tmp"
    for directory in (cache, temp, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp), XDG_CACHE_HOME=str(cache),
        HF_HOME=str(cache / "huggingface"), TORCH_HOME=str(cache / "torch"),
        CUDA_CACHE_PATH=str(cache / "cuda"), PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES=args.gpu if args.gpu is not None else env.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    command = [sys.executable, "-u"]
    config = "configs/experiment.json"
    with (LOGS / "runtime.txt").open("w", encoding="utf-8") as log:
        subprocess.run(
            command + ["-c", "import sys, torch; print(sys.version); "
                       "print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version()); "
                       "print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda:0'))"],
            cwd=ROOT, env=env, stdout=log, check=True,
        )
    (LOGS / "start_time.txt").write_text(
        datetime.datetime.now().astimezone().isoformat(timespec="seconds") + "\n", encoding="utf-8"
    )
    (LOGS / "gpu_index.txt").write_text(env["CUDA_VISIBLE_DEVICES"] + "\n", encoding="utf-8")
    for name in ("prepare", "run_gan", "run_sd", "make_figures"):
        subprocess.run(command + [f"scripts/{name}.py", "--config", config], cwd=ROOT, env=env, check=True)

    pngs = sorted(OUTPUTS.glob("*.png"))
    expected = {f"{method}_{style}.png" for method in ("gan", "sd") for style in ("monet", "vangogh", "ukiyoe")}
    if not expected.issubset(path.name for path in pngs):
        raise RuntimeError("The expected six PNG files were not all generated.")
    records = [f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}" for path in pngs if path.name in expected]
    (LOGS / "outputs_sha256.txt").write_bytes(("\n".join(records) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
