"""Fast CPU tests: no downloads, no pretrained weights."""

import numpy as np
import torch

from mars_gan.models import Critic, Generator
from mars_gan.pipeline import is_blown_out, normalise
from mars_gan.train_utils import gradient_penalty
from mars_gan.video import latent_loop
from mars_gan.weights import dedupe_state_dict, restore_aliases


def test_generator_layout_and_shape():
    gen = Generator().eval()
    assert sum(p.numel() for p in gen.parameters()) == 141_217_363
    with torch.no_grad():
        out = gen(torch.randn(1, 512, 1, 1))
    assert out.shape == (1, 3, 512, 512)
    assert out.abs().max() <= 1


def test_state_dict_alias_roundtrip():
    sd = Generator().state_dict()
    slim = dedupe_state_dict(sd)
    assert len(slim) < len(sd)
    assert set(restore_aliases(slim)) == set(sd)


def test_critic_and_gradient_penalty():
    critic = Critic(features_d=8)
    real, fake = torch.randn(2, 3, 512, 512), torch.randn(2, 3, 512, 512)
    assert critic(real).shape == (2, 1, 1, 1)
    gp = gradient_penalty(critic, real, fake)
    assert gp.ndim == 0 and torch.isfinite(gp)


def test_latent_loop_is_closed_and_on_sphere():
    keys = np.random.default_rng(0).standard_normal((4, 512)).astype(np.float32)
    path = latent_loop(keys, 40)
    assert path.shape == (40, 512)
    assert np.allclose(np.linalg.norm(path, axis=1), np.sqrt(512), rtol=1e-4)
    step = np.linalg.norm(path[1] - path[0])
    assert np.linalg.norm(path[0] - path[-1]) < 2 * step


def test_normalise_and_blown_out():
    z = normalise(torch.randn(3, 512) * 5)
    assert torch.allclose(z.norm(dim=1), torch.full((3,), 512 ** 0.5), rtol=1e-4)
    assert is_blown_out(np.full((8, 8, 3), 250, np.uint8))
    assert not is_blown_out(np.full((8, 8, 3), 120, np.uint8))
