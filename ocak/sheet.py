"""Make one contact sheet (JPEG) from several images.

    python ocak/sheet.py OUT.jpg COLUMNS CELL_WIDTH IMAGE...
"""
import sys

from PIL import Image


def main():
    out, cols, width = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    images = []
    for path in sys.argv[4:]:
        image = Image.open(path).convert("RGB")
        images.append(image.resize((width, int(image.height * width / image.width))))
    height = max(image.height for image in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * height))
    for n, image in enumerate(images):
        sheet.paste(image, ((n % cols) * width, (n // cols) * height))
    sheet.save(out, quality=88)


if __name__ == "__main__":
    main()
