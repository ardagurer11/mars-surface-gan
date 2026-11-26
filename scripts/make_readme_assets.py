"""Regenerate the images in assets/ that the README shows (needs a GPU for speed).

    python scripts/make_readme_assets.py --real-dir mars_1024

`--real-dir` is the folder of square training images (from `mars-prepare`);
it is used for the real-vs-generated figure.
"""

import argparse
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mars_gan import MarsGAN
from mars_gan.data import MarsImages
from mars_gan.video import write_video

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")

# Hand-picked from seeds 0-127; each image is `mars-generate -n 1 --seed <seed>`.
GALLERY_SEEDS = [25, 42, 50, 102, 29, 90, 2, 9, 118, 126, 115, 49, 22, 72, 116, 71]
# Hand-picked from loop seeds 100-107 and 200-223; `mars-video --frames 100 --keyframes 4 --seed 207`.
# The loop is seamless, so the GIF starts at LOOP_START, its strongest frame (GitHub shows frame 0 as the preview).
LOOP_SEED = 207
LOOP_START = 39


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in [f"/usr/share/fonts/truetype/dejavu/{name}", name]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap_lines(draw, lines, max_w, size, bold_first):
    """Word-wrap each line to max_w. Returns [(text, is_first_line_group)]."""
    out = []
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        f = font(size, bold=bold_first and i == 0)
        cur = ""
        for word in line.split():
            trial = f"{cur} {word}".strip()
            if cur and draw.textlength(trial, font=f) > max_w:
                out.append((cur, i == 0))
                cur = word
            else:
                cur = trial
        out.append((cur, i == 0))
    return out


def draw_lines(draw, lines, center, max_w, size, bold_first=False):
    """Draw centred, word-wrapped lines. The first line is dark (bold if bold_first), the rest grey."""
    wrapped = wrap_lines(draw, lines, max_w, size, bold_first)
    line_h = int(size * 1.3)
    y = center[1] - line_h * (len(wrapped) - 1) / 2
    for k, (text, first) in enumerate(wrapped):
        f = font(size, bold=bold_first and first)
        while draw.textlength(text, font=f) > max_w and f.size > 10:  # a single over-long word
            f = font(f.size - 1, bold=bold_first and first)
        draw.text((center[0], y + k * line_h), text, fill="#1a1a1a" if first else "#555555", font=f, anchor="mm")


def count_lines(lines, max_w, size, bold_first):
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    return len(wrap_lines(probe, lines, max_w, size, bold_first))


def tile(images, cols, size, col_labels=None, row_labels=None, captions=None, gap=6, font_size=20):
    """Grid of images with labels in their own margins, so no text covers an image.

    col_labels: one header per column, above the grid.
    row_labels: one label (str or list of lines) per row, in a column on the left.
    captions:   one caption (str or list of lines) per image, in a band below it.
    """
    rows = (len(images) + cols - 1) // cols
    top = int(font_size * 2) if col_labels else 0
    left = int(size * 0.85) if row_labels else 0
    cap_lines = max(count_lines(c, size - 12, font_size, True) for c in captions) if captions else 0
    cap_h = int(font_size * 1.3 * cap_lines + font_size * 0.9) if captions else 0
    cell_h = size + cap_h
    W = left + cols * size + (cols - 1) * gap
    H = top + rows * cell_h + (rows - 1) * gap
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        x, y = left + c * (size + gap), top + r * (cell_h + gap)
        canvas.paste(im.resize((size, size), Image.LANCZOS), (x, y))
        if captions:
            draw_lines(draw, captions[i], (x + size / 2, y + size + cap_h / 2), size - 12, font_size,
                       bold_first=True)
    for c, text in enumerate(col_labels or []):
        draw_lines(draw, text, (left + c * (size + gap) + size / 2, top / 2), size - 8, font_size)
    for r, text in enumerate(row_labels or []):
        draw_lines(draw, text, (left / 2, top + r * (cell_h + gap) + size / 2), left - 20, font_size,
                   bold_first=True)
    return canvas


def save_jpg(im, name):
    path = os.path.join(ASSETS, name)
    im.save(path, quality=88, optimize=True)
    print(f"{path}  {os.path.getsize(path) / 1e3:.0f} kB")


def make_samples(gan):
    images = [gan.generate(1, seed=s)[0] for s in GALLERY_SEEDS]
    save_jpg(tile(images, 4, 256, gap=4), "samples_grid.jpg")


def make_real_vs_generated(gan, real_dir, n=5):
    random.seed(0)
    torch.manual_seed(0)
    ds = MarsImages(real_dir)
    idx = random.sample(range(len(ds)), n)
    real = [Image.fromarray(((ds[i].permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8))
            for i in idx]
    fake = gan.generate(n, seed=3)
    save_jpg(tile(real + fake, n, 256, row_labels=[["Real", "Mastcam training views"], ["Generated", "by the model"]],
                  font_size=18), "real_vs_generated.jpg")


def make_interpolation(gan, rows=3, steps=7):
    rng = np.random.default_rng(11)
    images = []
    for _ in range(rows):
        a, b = gan.sample_latents(2, rng)
        for t in np.linspace(0, 1, steps):
            torch.manual_seed(0)  # same injected noise for every frame of a row
            images.append(Image.fromarray(gan.decode(((1 - t) * a + t * b)[None])[0]))
    labels = ["start"] + [f"{t:.2f}" for t in np.linspace(0, 1, steps)[1:-1]] + ["end"]
    save_jpg(tile(images, steps, 200, col_labels=labels, font_size=18), "interpolation.jpg")


def make_loop(gan):
    frames = gan.video_frames(num_frames=100, num_keyframes=4, seed=LOOP_SEED)
    frames = list(frames)
    frames = frames[LOOP_START:] + frames[:LOOP_START]
    frames = [np.asarray(Image.fromarray(f).resize((240, 240), Image.LANCZOS)) for f in frames]
    path = os.path.join(ASSETS, "loop.gif")
    write_video(frames, path, fps=20)
    print(f"{path}  {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="ardagurer/mars_surface_wgan_gp")
    p.add_argument("--real-dir", default=None, help="square training images for the real-vs-generated figure")
    args = p.parse_args()
    gan = MarsGAN.from_pretrained(args.weights)
    make_samples(gan)
    make_interpolation(gan)
    if args.real_dir:
        make_real_vs_generated(gan, args.real_dir)
    make_loop(gan)


if __name__ == "__main__":
    main()
