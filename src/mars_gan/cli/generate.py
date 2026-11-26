"""Generate 512x512 Mars surface images."""

import argparse
import os

from ..pipeline import MarsGAN, make_grid
from ..weights import DEFAULT_REPO_ID


def add_model_args(p):
    p.add_argument("--weights", default=DEFAULT_REPO_ID,
                   help=f"Hub repo id, model.safetensors, or training .pt (default: {DEFAULT_REPO_ID})")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (auto by default)")
    p.add_argument("--keep-blown-out", action="store_true",
                   help="do not redraw latents whose image is mostly white")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", "--num-images", type=int, default=4)
    p.add_argument("-o", "--output", default="outputs/mars.png", help="grid image path")
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save-individual", action="store_true", help="also save each image separately")
    add_model_args(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gan = MarsGAN.from_pretrained(args.weights, device=args.device)
    images = gan.generate(args.num_images, seed=args.seed, skip_blown_out=not args.keep_blown_out)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    make_grid(images, cols=args.cols).save(args.output)
    print(f"Saved {args.output}")
    if args.save_individual:
        stem, ext = os.path.splitext(args.output)
        for i, im in enumerate(images):
            im.save(f"{stem}_{i}{ext}")


if __name__ == "__main__":
    main()
