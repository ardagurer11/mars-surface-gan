"""Generator and critic of the Mars surface WGAN-GP.

Module and parameter names match the original training run so released
checkpoints load without remapping.
"""

import torch
import torch.nn as nn

LATENT_DIM = 512
IMAGE_SIZE = 512


class ResBlock(nn.Module):
    """Residual block that doubles the resolution with sub-pixel convolution (PixelShuffle).

    A small amount of per-pixel Gaussian noise (std 0.01) is added before the
    residual sum at every block, in training and at inference, which gives the
    output its fine grain.
    """

    def __init__(self, in_channels, out_channels, stride=1, noise_std=0.01):
        super().__init__()
        self.noise_std = noise_std
        if stride > 1:
            self.upsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
                nn.PixelShuffle(2),
            )
        else:
            self.upsample = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

        self.conv = nn.Sequential(
            self.upsample,
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = nn.Sequential()
        if stride > 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=1, bias=False),
                nn.PixelShuffle(2),
                nn.BatchNorm2d(out_channels),
            )
        elif in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.conv(x)
        if self.noise_std:
            out = out + self.noise_std * torch.randn(out.size(0), 1, out.size(2), out.size(3), device=out.device)
        return torch.relu(out + self.shortcut(x))


class Generator(nn.Module):
    """z (B, 512, 1, 1) -> image (B, 3, 512, 512) in [-1, 1]. ~141M parameters.

    A 4x4 transposed-convolution stem followed by seven PixelShuffle residual
    blocks: 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512.
    """

    def __init__(self, z_dim=LATENT_DIM, channels_img=3, features_g=128):
        super().__init__()
        f = features_g
        self.initial = nn.Sequential(
            nn.ConvTranspose2d(z_dim, f * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(f * 16),
            nn.ReLU(True),
        )
        self.res_layers = nn.Sequential(
            ResBlock(f * 16, f * 8, stride=2),
            ResBlock(f * 8, f * 4, stride=2),
            ResBlock(f * 4, f * 2, stride=2),
            ResBlock(f * 2, f, stride=2),
            ResBlock(f, f // 2, stride=2),
            ResBlock(f // 2, f // 4, stride=2),
            ResBlock(f // 4, f // 8, stride=2),
        )
        self.final = nn.Sequential(nn.Conv2d(f // 8, channels_img, 3, 1, 1), nn.Tanh())

    def forward(self, z):
        return self.final(self.res_layers(self.initial(z)))


class Critic(nn.Module):
    """WGAN critic: image (B, 3, 512, 512) -> unbounded score (B, 1, 1, 1).

    Uses InstanceNorm instead of BatchNorm because the gradient penalty is
    computed per sample.
    """

    def __init__(self, channels_img=3, features_d=128):
        super().__init__()
        f = features_d
        self.disc = nn.Sequential(
            nn.Conv2d(channels_img, f, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            self._block(f, f * 2),        # 256 -> 128
            self._block(f * 2, f * 4),    # 128 -> 64
            self._block(f * 4, f * 8),    # 64 -> 32
            self._block(f * 8, f * 16),   # 32 -> 16
            self._block(f * 16, f * 32),  # 16 -> 8
            nn.Conv2d(f * 32, 1, 8, 1, 0, bias=False),
        )

    @staticmethod
    def _block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.disc(x)


def weights_init(m):
    """DCGAN initialisation: N(0, 0.02) convolutions, N(1, 0.02) BatchNorm scales."""
    name = m.__class__.__name__
    if "Conv" in name:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in name:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
