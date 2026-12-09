import functools
import sys

import numpy as np
import torch
from PIL import Image

from common import LOGS, OUTPUTS, ROOT, benchmark, read_config, read_prepared, save_json, save_png

sys.path.insert(0, str(ROOT / "vendor/cyclegan-src"))
from models.networks import ResnetGenerator


def main():
    config = read_config()
    image, crop = read_prepared()
    device = torch.device("cuda:0")
    norm = functools.partial(torch.nn.InstanceNorm2d, affine=False, track_running_stats=False)
    net = ResnetGenerator(3, 3, ngf=64, norm_layer=norm, use_dropout=False, n_blocks=9)
    net.to(device).eval()
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
    pixels = pixels.to(device=device, dtype=torch.float32).div(127.5).sub(1)
    records = []

    for style in config["styles"]:
        style_id = style["id"]
        checkpoint = ROOT / f"models/cyclegan/style_{style_id}.pth"
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        expected = net.state_dict()
        # Older checkpoints may store buffers absent in current InstanceNorm.
        legacy = [
            key for key in state
            if key not in expected and key.rsplit(".", 1)[-1]
            in {"running_mean", "running_var", "num_batches_tracked"}
        ]
        for key in legacy:
            del state[key]
        net.load_state_dict(state, strict=True)
        del state

        @torch.inference_mode()
        def infer():
            return net(pixels)

        result, record = benchmark(infer, config["repeats"])
        rgb = result[0].add(1).mul(127.5).clamp(0, 255).round()
        output = Image.fromarray(rgb.to(torch.uint8).permute(1, 2, 0).cpu().numpy()).crop(crop)
        name = f"gan_{style_id}.png"
        save_png(output, OUTPUTS / name)
        record.update(style=style_id, checkpoint=checkpoint.name, precision="FP32",
                      legacy_buffers=legacy, output=name)
        records.append(record)
        print(style_id, record["median_ms"], record["peak_allocated_mib"], flush=True)

    save_json(records, LOGS / "gan.json")


if __name__ == "__main__":
    main()
