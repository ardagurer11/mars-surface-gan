"""Render a seamless looping video that drifts through the generator's latent space."""

import argparse
import os

from ..pipeline import MarsGAN
from ..video import write_video
from .generate import add_model_args


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", "--output", default="outputs/mars_loop.mp4", help=".mp4 or .gif")
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--keyframes", type=int, default=10,
                   help="random latents the loop passes through; more = faster changes")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-blend", action="store_true", help="disable the 3-frame temporal blend")
    p.add_argument("--size", type=int, default=None, help="resize frames (e.g. 256 for small GIFs)")
    p.add_argument("--seed", type=int, default=None)
    add_model_args(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gan = MarsGAN.from_pretrained(args.weights, device=args.device)
    frames = gan.video_frames(num_frames=args.frames, num_keyframes=args.keyframes, seed=args.seed,
                              batch_size=args.batch_size, temporal_blend=not args.no_blend,
                              skip_blown_out=not args.keep_blown_out)
    if args.size:
        from PIL import Image
        import numpy as np
        frames = (np.asarray(Image.fromarray(f).resize((args.size, args.size), Image.LANCZOS)) for f in frames)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    write_video(frames, args.output, fps=args.fps)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
