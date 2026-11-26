"""Resize and center-crop raw rover photos into square training images."""

import argparse
import os

from PIL import Image, ImageOps
from tqdm.auto import tqdm

from ..data import list_images


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="folder of raw photos (e.g. Mastcam DRCL JPGs)")
    p.add_argument("--output", required=True, help="folder for the square training images")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--min-side", type=int, default=512, help="skip photos whose short side is smaller")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.output, exist_ok=True)
    kept = skipped = 0
    for path in tqdm(list_images(args.input)):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                if min(im.size) < args.min_side:
                    skipped += 1
                    continue
                out = ImageOps.fit(im, (args.size, args.size), method=Image.Resampling.LANCZOS)
        except OSError as e:
            print(f"skipping {path}: {e}")
            skipped += 1
            continue
        name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
        out.save(os.path.join(args.output, name), "JPEG", quality=95)
        kept += 1
    print(f"Wrote {kept} images to {args.output} ({skipped} skipped)")


if __name__ == "__main__":
    main()
