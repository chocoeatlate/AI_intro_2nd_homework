import torch
from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

from common import LOGS, OUTPUTS, ROOT, benchmark, read_config, read_prepared, save_json, save_png


def main():
    config = read_config()
    params = config["diffusion"]
    image, crop = read_prepared()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        ROOT / "models/sd15", variant="fp16", torch_dtype=torch.float16,
        use_safetensors=True, local_files_only=True,
    ).to("cuda:0")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    records = []

    for style in config["styles"]:
        prompt = f"{config['subject']}, {style['prompt']}"
        if len(pipe.tokenizer(prompt).input_ids) > pipe.tokenizer.model_max_length:
            raise ValueError(f"Prompt overflow: {style['id']}")
        timesteps = []

        def step_end(_pipe, _index, timestep, kwargs):
            timesteps.append(timestep)
            return kwargs

        @torch.inference_mode()
        def infer():
            timesteps.clear()
            generator = torch.Generator(device="cpu").manual_seed(params["seed"])
            return pipe(
                prompt=prompt, negative_prompt="", image=image, generator=generator,
                num_inference_steps=params["steps"], strength=params["strength"],
                guidance_scale=params["guidance"], eta=params["eta"],
                callback_on_step_end=step_end, callback_on_step_end_tensor_inputs=[],
            )

        result, record = benchmark(infer, config["repeats"])
        if result.nsfw_content_detected and any(result.nsfw_content_detected):
            raise RuntimeError(f"Safety checker flagged {style['id']}")
        if result.images[0].size != image.size:
            raise ValueError("The diffusion pipeline changed the input dimensions.")
        name = f"sd_{style['id']}.png"
        save_png(result.images[0].crop(crop), OUTPUTS / name)
        record.update(style=style["id"], prompt=prompt, precision="FP16",
                      scheduler="DDIM", actual_steps=len(timesteps), params=params, output=name)
        records.append(record)
        print(style["id"], record["median_ms"], record["peak_allocated_mib"], len(timesteps), flush=True)

    save_json(records, LOGS / "sd.json")


if __name__ == "__main__":
    main()
