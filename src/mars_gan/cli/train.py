"""Train the Mars WGAN-GP on a folder of square images (see `mars-prepare`).

Defaults reproduce the released model: WGAN with gradient penalty (lambda 10),
5 critic steps per generator step, Adam lr 5e-5 with betas (0, 0.9) for both
networks, batch 16, 300 epochs, 512 px random-rotation crops.
"""

import argparse
import csv
import glob
import os
import re
import time

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..data import MarsImages
from ..models import LATENT_DIM, Critic, Generator, weights_init
from ..pipeline import default_device, make_grid, normalise, to_uint8
from ..train_utils import gradient_penalty
from ..weights import load_generator_state_dict, resolve_weights


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder of square training images")
    p.add_argument("--output-dir", default="runs/mars512")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr-g", type=float, default=5e-5)
    p.add_argument("--lr-d", type=float, default=5e-5)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.9)
    p.add_argument("--critic-iters", type=int, default=5)
    p.add_argument("--lambda-gp", type=float, default=10.0)
    p.add_argument("--features-g", type=int, default=128)
    p.add_argument("--features-d", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for the latest in output-dir")
    p.add_argument("--init-weights", default=None, help="start the generator from released weights (fine-tuning)")
    p.add_argument("--keep-checkpoints", type=int, default=3, help="epoch checkpoints to keep (~3.8 GB each)")
    p.add_argument("--step-sleep", type=float, default=0.0,
                   help="seconds to pause after each generator step (lowers sustained power draw)")
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many generator steps (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def latest_checkpoint(ckpt_dir):
    found = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    return max(found, key=lambda f: int(re.findall(r"epoch_(\d+)", f)[-1])) if found else None


def save_curve(log_path, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        return
    plt.figure(figsize=(8, 4))
    plt.plot([int(r["epoch"]) for r in rows], [float(r["w_dist"]) for r in rows], marker=".")
    plt.xlabel("epoch")
    plt.ylabel("estimated Wasserstein distance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


@torch.no_grad()
def save_samples(gen, z, path):
    gen.eval()
    from PIL import Image
    make_grid([Image.fromarray(f) for f in to_uint8(gen(z))], cols=2).save(path)
    gen.train()


def main(argv=None):
    args = parse_args(argv)
    device = args.device or default_device()
    torch.manual_seed(args.seed)

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    sample_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "log.csv")

    dataset = MarsImages(args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=device == "cuda", drop_last=False)
    print(f"{len(dataset)} images, {len(loader)} generator steps per epoch")

    gen = Generator(LATENT_DIM, 3, args.features_g).to(device)
    critic = Critic(3, args.features_d).to(device)
    gen.apply(weights_init)
    critic.apply(weights_init)
    if args.init_weights:
        gen.load_state_dict(load_generator_state_dict(resolve_weights(args.init_weights)))
        print(f"Generator initialised from {args.init_weights}")
    print(f"generator {sum(p.numel() for p in gen.parameters()) / 1e6:.0f}M params, "
          f"critic {sum(p.numel() for p in critic.parameters()) / 1e6:.0f}M params")

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr_g, betas=(args.beta1, args.beta2))
    opt_d = torch.optim.Adam(critic.parameters(), lr=args.lr_d, betas=(args.beta1, args.beta2))

    start_epoch, step = 0, 0
    resume = latest_checkpoint(ckpt_dir) if args.resume == "auto" else args.resume
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        gen.load_state_dict(ckpt["state_dict_gen"])
        critic.load_state_dict(ckpt["state_dict_disc"])
        opt_g.load_state_dict(ckpt["optimizer_gen"])
        opt_d.load_state_dict(ckpt["optimizer_disc"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt.get("step", 0)
        print(f"Resumed from {resume} (epoch {ckpt['epoch']})")

    g = torch.Generator().manual_seed(1234)
    fixed_z = normalise(torch.randn(4, LATENT_DIM, generator=g)).view(4, LATENT_DIM, 1, 1).to(device)

    new_log = not os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["epoch", "step", "w_dist", "gp", "loss_g"])

    done = False
    for epoch in range(start_epoch, args.epochs):
        gen.train()
        sums = {"w": 0.0, "gp": 0.0, "g": 0.0}
        n = 0
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for real in bar:
            real = real.to(device, non_blocking=True)
            b = real.size(0)

            # Critic: maximise E[critic(real)] - E[critic(fake)] with a gradient penalty.
            for _ in range(args.critic_iters):
                fake = gen(torch.randn(b, LATENT_DIM, 1, 1, device=device))
                w_dist = critic(real).mean() - critic(fake.detach()).mean()
                gp = gradient_penalty(critic, real, fake.detach())
                opt_d.zero_grad(set_to_none=True)
                (-w_dist + args.lambda_gp * gp).backward()
                opt_d.step()

            # Generator: maximise critic(fake).
            fake = gen(torch.randn(b, LATENT_DIM, 1, 1, device=device))
            loss_g = -critic(fake).mean()
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            step += 1

            n += 1
            sums["w"] += w_dist.item()
            sums["gp"] += gp.item()
            sums["g"] += loss_g.item()
            bar.set_postfix(w_dist=f"{sums['w'] / n:.1f}")
            if args.step_sleep:
                time.sleep(args.step_sleep)
            if args.max_steps and step >= args.max_steps:
                done = True
                break

        log.writerow([epoch, step, sums["w"] / n, sums["gp"] / n, sums["g"] / n])
        log_file.flush()
        save_samples(gen, fixed_z, os.path.join(sample_dir, f"epoch_{epoch:03d}.png"))
        save_curve(log_path, os.path.join(args.output_dir, "w_distance.png"))

        path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
        torch.save({"epoch": epoch, "step": step,
                    "state_dict_gen": gen.state_dict(), "state_dict_disc": critic.state_dict(),
                    "optimizer_gen": opt_g.state_dict(), "optimizer_disc": opt_d.state_dict()}, path)
        old = sorted(glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")))
        for stale in old[:-args.keep_checkpoints] if args.keep_checkpoints > 0 else []:
            os.remove(stale)
        print(f"Saved {path}")
        if done:
            break
    log_file.close()


if __name__ == "__main__":
    main()
