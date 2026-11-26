"""Training images and augmentation.

Training reads square, standardised photos (see `mars-prepare`) and draws a
random 512x512 view from each: random horizontal and vertical flips, a random
rotation of up to +-180 degrees after 200 px of reflection padding (so no
empty corners appear), then a center crop. The model therefore learns
orientation-free ground texture rather than whole rover scenes.
"""

import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def list_images(root):
    return sorted(os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(IMAGE_EXTS))


def train_transform(size=512, pad=200):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Pad(padding=pad, padding_mode="reflect"),
        transforms.RandomRotation(degrees=180, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(size),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])


class MarsImages(Dataset):
    def __init__(self, root, size=512):
        self.paths = list_images(root)
        if not self.paths:
            raise FileNotFoundError(f"No images in {root}")
        self.transform = train_transform(size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
        return self.transform(image)
