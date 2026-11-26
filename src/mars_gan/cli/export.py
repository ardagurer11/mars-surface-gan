"""Turn a training checkpoint into a Hugging Face release folder.

Writes <out-dir>/model.safetensors (generator only, fp32, ~0.57 GB) and
config.json, and copies the model card and sample image. Upload the folder
with `hf upload <user>/<repo> <out-dir> .`
"""

import argparse
import json
import os
import shutil

import torch

from ..models import IMAGE_SIZE, LATENT_DIM, Generator
from ..weights import WEIGHTS_NAME, dedupe_state_dict, load_generator_state_dict


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="training checkpoint (.pt)")
    p.add_argument("--out-dir", default="hf_release")
    p.add_argument("--model-card", default="huggingface/README.md")
    p.add_argument("--extra", nargs="*", default=["assets/samples_grid.jpg"])
    return p.parse_args(argv)


def main(argv=None):
    from safetensors.torch import save_file

    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    state = load_generator_state_dict(args.checkpoint)
    Generator().load_state_dict(state)  # fails loudly on a mismatch
    state = {k: v.detach().clone().contiguous() for k, v in dedupe_state_dict(state).items()}
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    meta = {"epoch": str(ckpt.get("epoch", ""))}
    save_file(state, os.path.join(args.out_dir, WEIGHTS_NAME), metadata=meta)

    config = {
        "architecture": "Generator (PixelShuffle ResNet)",
        "library": "mars_gan",
        "training": "WGAN-GP",
        "parameters": sum(p.numel() for p in Generator().parameters()),
        "latent_dim": LATENT_DIM,
        "image_size": IMAGE_SIZE,
        "features_g": 128,
        "latent_normalisation": "unit sphere scaled to sqrt(latent_dim)",
        **meta,
    }
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    for src in [args.model_card, *args.extra]:
        if src and os.path.isfile(src):
            shutil.copy(src, os.path.join(args.out_dir, "README.md" if src == args.model_card else os.path.basename(src)))
        elif src:
            print(f"note: {src} not found, skipped")

    print(f"Release folder ready: {args.out_dir}")
    for name in sorted(os.listdir(args.out_dir)):
        print(f"  {name:24s} {os.path.getsize(os.path.join(args.out_dir, name)) / 1e6:9.1f} MB")


if __name__ == "__main__":
    main()
