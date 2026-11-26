"""High-level inference: sample Mars surface images and render looping latent-walk videos."""

import numpy as np
import torch
from PIL import Image

from .models import LATENT_DIM, Generator
from .weights import DEFAULT_REPO_ID, load_generator_state_dict, resolve_weights


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def to_uint8(images):
    """(B, 3, H, W) in [-1, 1] -> (B, H, W, 3) uint8 numpy."""
    x = (images.float().clamp(-1, 1) * 0.5 + 0.5) * 255.0
    return x.round().byte().permute(0, 2, 3, 1).cpu().numpy()


def is_blown_out(frame, white_threshold=200, coverage=0.5):
    """True if more than `coverage` of the pixels are brighter than `white_threshold`.

    A small share of latents decode to an over-exposed, nearly white image
    (the training photos include some sky and bright dust). These are skipped
    by default.
    """
    return bool((frame.mean(axis=2) > white_threshold).mean() > coverage)


def normalise(z):
    """Project latents onto the sphere of radius sqrt(dim), where N(0, I) samples concentrate."""
    return z / z.norm(dim=1, keepdim=True).clamp(min=1e-8) * (z.shape[1] ** 0.5)


def make_grid(images, cols=None, gap=0):
    """Tile a list of equally sized PIL images."""
    cols = cols or min(len(images), 4)
    rows = (len(images) + cols - 1) // cols
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), "white")
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return grid


class MarsGAN:
    """Unconditional 512x512 Mars surface generator.

    Example:
        >>> gan = MarsGAN.from_pretrained()
        >>> images = gan.generate(4, seed=0)
        >>> images[0].save("mars.png")
    """

    def __init__(self, generator, device):
        self.generator = generator.eval()
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(cls, source=DEFAULT_REPO_ID, device=None, revision=None):
        """`source`: Hub repo id (default), a local model.safetensors, a folder holding it, or a training .pt."""
        device = device or default_device()
        gen = Generator()
        gen.load_state_dict(load_generator_state_dict(resolve_weights(source, revision)))
        return cls(gen.to(device), device)

    @torch.no_grad()
    def decode(self, z):
        """(B, 512) latents -> (B, 512, 512, 3) uint8. Latents are normalised first."""
        z = normalise(torch.as_tensor(z, dtype=torch.float32, device=self.device))
        return to_uint8(self.generator(z.view(-1, LATENT_DIM, 1, 1)))

    def _seed(self, seed):
        # The generator draws its own per-block noise from the global RNG, so
        # reproducibility needs the global seed as well as the latent seed.
        if seed is not None:
            torch.manual_seed(seed)
        return np.random.default_rng(seed)

    def sample_latents(self, n, rng, skip_blown_out=True, white_threshold=200, coverage=0.5, max_tries=50):
        """Draw n latents, redrawing any whose image is blown out."""
        out = []
        for _ in range(n):
            for _ in range(max_tries if skip_blown_out else 1):
                z = rng.standard_normal(LATENT_DIM).astype(np.float32)
                if not skip_blown_out or not is_blown_out(self.decode(z[None])[0], white_threshold, coverage):
                    break
            out.append(z)
        return np.stack(out)

    def generate(self, num_images=4, seed=None, skip_blown_out=True, batch_size=8):
        """Return `num_images` PIL images."""
        rng = self._seed(seed)
        z = self.sample_latents(num_images, rng, skip_blown_out)
        frames = np.concatenate([self.decode(z[i:i + batch_size]) for i in range(0, len(z), batch_size)])
        return [Image.fromarray(f) for f in frames]

    def video_frames(self, num_frames=600, num_keyframes=10, seed=None, batch_size=8,
                     temporal_blend=True, skip_blown_out=True, progress=True):
        """Yield the frames (uint8 numpy) of a seamless looping walk through latent space.

        Keyframe latents are joined by a periodic cubic spline, so the walk has
        no pauses at keyframes and the last frame flows back into the first.
        """
        from .video import latent_loop

        rng = self._seed(seed)
        path = latent_loop(self.sample_latents(num_keyframes, rng, skip_blown_out), num_frames)

        starts = range(0, num_frames, batch_size)
        if progress:
            from tqdm.auto import tqdm
            starts = tqdm(starts, desc="frames", unit="batch")

        history = []
        weights = np.array([0.15, 0.25, 0.60])
        for s in starts:
            for frame in self.decode(path[s:s + batch_size]):
                if not temporal_blend:
                    yield frame
                    continue
                history = (history + [frame.astype(np.float32)])[-3:]
                w = weights[:len(history)] / weights[:len(history)].sum()
                yield sum(wi * f for wi, f in zip(w, history)).astype(np.uint8)
