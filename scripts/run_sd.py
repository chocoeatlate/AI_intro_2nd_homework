"""Stable Diffusion img2img at the native photo resolution."""

import math

import torch
from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

from common import LOGS, OUTPUTS, ROOT, benchmark, read_config, read_prepared, save_json, save_png


def starts(length, tile, overlap):
    intervals = math.ceil((length - tile) / (tile - overlap))
    if intervals <= 0:
        return [0]
    return [round(i * (length - tile) / intervals) for i in range(intervals + 1)]


class OverlappingDenoiser:
    def __init__(self, shape, tile, overlap, device):
        height, width = shape
        h, w = min(tile, height), min(tile, width)
        self.positions = [
            (slice(y, y + h), slice(x, x + w))
            for y in starts(height, h, overlap)
            for x in starts(width, w, overlap)
        ]
        # Sample the window strictly inside its endpoints, including at image boundaries.
        wy = torch.hann_window(h + 2, periodic=False, device=device)[1:-1]
        wx = torch.hann_window(w + 2, periodic=False, device=device)[1:-1]
        self.window = wy[:, None] * wx[None, :]
        self.weight = torch.zeros((height, width), device=device, dtype=torch.float32)
        for y, x in self.positions:
            self.weight[y, x] += self.window

    def predict(self, pipe, latents, timestep, positive, negative, guidance, tile_batch):
        combined = torch.zeros_like(latents, dtype=torch.float32)
        for start in range(0, len(self.positions), tile_batch):
            batch = self.positions[start:start + tile_batch]
            n = len(batch)
            tiles = torch.cat([latents[..., y, x] for y, x in batch])
            inputs = pipe.scheduler.scale_model_input(torch.cat((tiles, tiles)), timestep)
            text = torch.cat((negative.expand(n, -1, -1), positive.expand(n, -1, -1)))
            free, conditioned = pipe.unet(inputs, timestep, encoder_hidden_states=text,
                                          return_dict=False)[0].chunk(2)
            noise = free + guidance * (conditioned - free)
            for (y, x), estimate in zip(batch, noise):
                combined[..., y, x] += estimate.float() * self.window
        return (combined / self.weight).to(latents.dtype)


def main():
    config = read_config()
    params = config["diffusion"]
    image, crop = read_prepared()
    device = torch.device("cuda:0")
    dtype = torch.float16
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        ROOT / "models/sd15", variant="fp16", torch_dtype=dtype,
        use_safetensors=True, local_files_only=True,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.enable_tiling()

    factor = pipe.vae_scale_factor
    pixels = pipe.image_processor.preprocess(image, height=image.height, width=image.width)
    if pixels.shape[-2:] != (image.height, image.width):
        raise ValueError("Preprocessing changed the native-size input.")
    tiled = OverlappingDenoiser(
        (image.height // factor, image.width // factor),
        params["tile_size"] // factor, params["overlap"] // factor, device,
    )
    records = []

    for style in config["styles"]:
        # The photo supplies the subject. Text specifies only the shared target style.
        prompt = style["prompt"]

        @torch.inference_mode()
        def infer():
            generator = torch.Generator(device="cpu").manual_seed(params["seed"])
            positive, negative = pipe.encode_prompt(prompt, device, 1, True, negative_prompt="")
            pipe.scheduler.set_timesteps(params["steps"], device=device)
            timesteps, actual_steps = pipe.get_timesteps(params["steps"], params["strength"], device)
            latents = pipe.prepare_latents(pixels, timesteps[:1], 1, 1, dtype, device, generator)
            for step in timesteps:
                noise = tiled.predict(pipe, latents, step, positive, negative,
                                      params["guidance"], params["tile_batch"])
                latents = pipe.scheduler.step(noise, step, latents, eta=params["eta"],
                                             return_dict=False)[0]

            decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
            if not torch.isfinite(decoded).all():
                raise RuntimeError(f"Non-finite values in the decoded image: {style['id']}")
            decoded, flags = pipe.run_safety_checker(decoded, device, dtype)
            if flags and any(flags):
                raise RuntimeError(f"Safety checker flagged {style['id']}")
            return pipe.image_processor.postprocess(decoded, output_type="pil")[0], actual_steps

        (result, steps), record = benchmark(infer, config["repeats"])
        if result.size != image.size:
            raise ValueError(f"Expected {image.size}, got {result.size}")
        name = f"sd_{style['id']}.png"
        save_png(result.crop(crop), OUTPUTS / name)
        record.update(style=style["id"], prompt=prompt, precision="FP16", scheduler="DDIM",
                      actual_steps=steps, latent_tiles=len(tiled.positions), params=params, output=name)
        records.append(record)
        print(style["id"], record["median_ms"], record["peak_allocated_mib"], steps, flush=True)

    save_json(records, LOGS / "sd.json")


if __name__ == "__main__":
    main()
