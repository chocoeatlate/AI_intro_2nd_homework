from PIL import Image

from common import FIGURES, OUTPUTS, PREPARED, read_config, save_png


def montage(images, columns, gap=8):
    width, height = images[0].size
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (width + gap) - gap, rows * (height + gap) - gap), "white")
    for index, image in enumerate(images):
        x, y = index % columns, index // columns
        canvas.paste(image, (x * (width + gap), y * (height + gap)))
    return canvas


def main():
    config = read_config()
    reference = Image.open(PREPARED / "reference.png").convert("RGB")
    styles = [style["id"] for style in config["styles"]]
    results = {}
    for method in ("gan", "sd"):
        for style in styles:
            image = Image.open(OUTPUTS / f"{method}_{style}.png").convert("RGB")
            if image.size != reference.size or all(high == low for low, high in image.getextrema()):
                raise ValueError(f"Invalid image for {method} / {style}")
            results[method, style] = image

    save_png(montage(list(results.values()), 3), FIGURES / "overview.png")
    for style in styles:
        condition = (reference, results["gan", style], results["sd", style])
        for region, box in config["regions"].items():
            crops = [image.crop(tuple(box)) for image in condition]
            save_png(montage(crops, 3), FIGURES / f"{style}_{region}.png")


if __name__ == "__main__":
    main()
