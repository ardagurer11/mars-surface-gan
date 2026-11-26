"""Mars Surface GAN: a WGAN-GP that generates 512x512 Martian ground texture."""

from .models import Critic, Generator
from .pipeline import MarsGAN

__version__ = "1.0.0"
__all__ = ["MarsGAN", "Generator", "Critic", "__version__"]
