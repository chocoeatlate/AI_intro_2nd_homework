import shutil

from PIL import Image

from common import FIGURES, OUTPUTS, ROOT, read_config, read_prepared, save_png


def montage(images, columns, gap=8):
    width, height = images[0].size
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (width + gap) - gap, rows * (height + gap) - gap), "white")
    for index, image in enumerate(images):
        x, y = index % columns, index // columns
        canvas.paste(image, (x * (width + gap), y * (height + gap)))
    return canvas


def for_print(image, width):
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def main():
    config = read_config()
    prepared, image_box = read_prepared()
    reference = prepared.crop(image_box)
    FIGURES.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / config["input"], FIGURES / "reference.jpg")
    styles = [style["id"] for style in config["styles"]]
    overview = []
    crops = {
        (style, region): [for_print(reference.crop(tuple(box)), 380)]
        for style in styles for region, box in config["regions"].items()
    }
    for method in ("gan", "sd"):
        for style in styles:
            with Image.open(OUTPUTS / f"{method}_{style}.png") as source:
                image = source.convert("RGB")
            if image.size != reference.size or all(high == low for low, high in image.getextrema()):
                raise ValueError(f"Invalid image for {method} / {style}")
            overview.append(for_print(image, 660))
            for region, box in config["regions"].items():
                crops[style, region].append(for_print(image.crop(tuple(box)), 380))

    save_png(montage(overview, 3), FIGURES / "overview.png")
    for (style, region), images in crops.items():
        save_png(montage(images, 3), FIGURES / f"{style}_{region}.png")


if __name__ == "__main__":
    main()
