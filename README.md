# Mars Surface GAN

A WGAN-GP trained from scratch on 1,202 photos from NASA's Curiosity rover.
It generates endless 512×512 Martian ground (sand, layered bedrock, pebbles and dust) and renders seamless looping videos that drift through its latent space.

<p align="center">
  <img src="assets/loop.gif" width="360" alt="Looping video drifting through generated Mars terrain">
  <br><em>Hand-picked loop: <code>mars-video --frames 100 --keyframes 4 --seed 207</code></em>
</p>

<p align="center">
  <img src="assets/samples_grid.jpg" width="80%" alt="Sixteen generated Mars surface images">
  <br><em>Sixteen hand-picked samples. Each is <code>mars-generate -n 1 --seed &lt;seed&gt;</code> with the seeds listed in <code>scripts/make_readme_assets.py</code>. The real-vs-generated comparison below is not hand-picked.</em>
</p>

**Weights:** [huggingface.co/ardagurer/mars_surface_wgan_gp](https://huggingface.co/ardagurer/mars_surface_wgan_gp) (downloaded automatically on first use)

---

## Contents

- [Installation](#installation)
- [Generate images](#generate-images)
- [Looping videos](#looping-videos)
- [Weights](#weights)
- [Training](#training)
- [Model details](#model-details)
- [Limitations](#limitations)
- [License and credits](#license-and-credits)

## Installation

```bash
git clone https://github.com/ardagurer11/mars-surface-gan.git
cd mars-surface-gan
pip install -e .              # inference
pip install -e ".[train]"     # + training extras
```

Requires Python 3.9+ and PyTorch 2.0+. Install the PyTorch build that matches your CUDA version first ([pytorch.org](https://pytorch.org/get-started/locally/)).
A GPU is recommended. Apple Silicon (`mps`) and CPU also work, only more slowly.

## Generate images

```bash
mars-generate -n 16 --seed 0 -o outputs/mars.png
```

From Python:

```python
from mars_gan import MarsGAN

gan = MarsGAN.from_pretrained()
images = gan.generate(4, seed=0)      # list of 512x512 PIL images
images[0].save("mars.png")
```

The model is unconditional, so a seed is all it takes.
About 8 % of random latents decode to an over-exposed, nearly white image (the training photos contain some sky and bright dust).
Those latents are redrawn automatically. Pass `--keep-blown-out` to turn this off.

<p align="center">
  <img src="assets/real_vs_generated.jpg" width="95%" alt="Real Mastcam training views above generated images">
  <br><em>Random training views and random samples (<code>mars-generate -n 5 --seed 3</code>).</em>
</p>

## Looping videos

`mars-video` picks a few random keyframe latents and joins them with a periodic cubic spline.
The video moves at a constant speed, never pauses at a keyframe, and its last frame flows back into the first.

```bash
mars-video --frames 600 --keyframes 10 --fps 30 --seed 1 -o outputs/mars_loop.mp4
```

| Flag | Default | What it does |
|---|---|---|
| `--frames` | 600 | video length (600 frames = 20 s at 30 fps) |
| `--keyframes` | 10 | latents the loop passes through. More keyframes give faster changes |
| `--no-blend` | off | disable the light 3-frame temporal blend that softens the per-frame grain |
| `--size` | 512 | resize frames, for example `--size 256 -o loop.gif` for a small GIF |
| `--seed` | random | makes the video reproducible |

A 20-second loop renders in under 10 seconds on an NVIDIA GB10.

Walking in a straight line between two latents shows how smoothly one terrain turns into another:

<p align="center">
  <img src="assets/interpolation.jpg" width="95%" alt="Three rows of images interpolating between two latents">
</p>

## Weights

The weights are not stored in this Git repository. They live on the Hugging Face Hub:

| File | Size | Contents |
|---|---|---|
| `model.safetensors` | 565 MB | generator weights after 300 epochs (fp32). This is what inference loads |
| `mars_latest.pt` | 3.8 GB | full training checkpoint: generator, critic and both optimizers (for resuming training) |
| `config.json` | | architecture details |

`MarsGAN.from_pretrained()` and the CLI commands download the weights on first use into `~/.cache/huggingface`.
To use a local copy:

```bash
mars-generate --weights path/to/model.safetensors     # generator weights
mars-generate --weights path/to/mars_latest.pt        # a training checkpoint
mars-generate --weights path/to/folder                # a folder with either file
```

To download ahead of time:

```bash
hf download ardagurer/mars_surface_wgan_gp model.safetensors config.json --local-dir weights/
```

## Training

### 1. Download the photos

The training set is every calibrated color Mastcam image (`*_DRCL.JPG`) from 23 sols between sol 1087 and sol 1312 (August 2015 to April 2016), 1,202 photos in total.
They come from the NASA Planetary Data System.

```bash
pip install -e ".[dataset]"
python scripts/download_mastcam.py --out mars_raw                  # the 23 sols of the release
python scripts/download_mastcam.py --list-sols                     # every sol in the PDS volume
python scripts/download_mastcam.py --out mars_raw --sols 1400 1401 # or pick your own
```

### 2. Standardize

Each photo is resized and center-cropped to 1024×1024:

```bash
mars-prepare --input mars_raw --output mars_1024
```

### 3. Train

```bash
mars-train --data mars_1024 --output-dir runs/mars512
```

Every training sample is a random 512×512 view of a 1024 px photo.
The photo is flipped at random, padded by 200 px of mirrored border, rotated by up to ±180° and center-cropped.
Because of the rotation the model learns orientation-free ground texture rather than whole rover scenes.

| Setting | Value |
|---|---|
| Objective | WGAN with gradient penalty, λ = 10 |
| Critic steps per generator step | 5 |
| Optimizer | Adam, lr 5e-5 for both networks, betas (0, 0.9) |
| Batch size | 16 (76 generator steps per epoch) |
| Epochs | 300 |
| Precision | fp32 |

The release took about 11.5 minutes per epoch, roughly 58 hours in total, on one NVIDIA DGX Spark (GB10).
Each epoch writes a checkpoint to `checkpoints/epoch_XXX.pt` (3.8 GB, the last 3 are kept), a sample grid from fixed latents, `log.csv` and a Wasserstein-distance plot.

```bash
mars-train --data mars_1024 --output-dir runs/mars512 --resume auto                         # continue a run
mars-train --data my_terrain --output-dir runs/finetune --init-weights ardagurer/mars_surface_wgan_gp --epochs 50
```

The original run paused for 0.1 s after every generator step. `--step-sleep 0.1` does the same.

### 4. Export and publish

```bash
mars-export runs/mars512/checkpoints/epoch_299.pt --out-dir hf_release
hf upload <your-username>/<repo> hf_release .
```

This writes the generator weights as `model.safetensors` together with `config.json`, the model card from `huggingface/README.md` and a sample image.

## Model details

```mermaid
flowchart LR
    Z["z ~ N(0, I)<br/>512-d, normalised"] --> S["4×4 stem<br/>2048 ch"]
    S --> R["7 PixelShuffle<br/>residual blocks<br/>4 → 512 px"]
    R --> O["3×3 conv + tanh<br/>512×512 RGB"]
    O -.-> C["critic (training only)<br/>6 strided convs +<br/>InstanceNorm"]
```

| Part | Details |
|---|---|
| Generator (141M) | `ConvTranspose` stem to 4×4×2048, then seven residual blocks that each double the resolution with sub-pixel convolution (PixelShuffle) and halve the channels (2048 → 16). Each block adds Gaussian noise (std 0.01) per pixel, also at inference, which gives the images their fine grain. BatchNorm + ReLU. |
| Critic (179M) | Six stride-2 4×4 convolutions (128 → 4096 channels) with InstanceNorm and LeakyReLU, then an 8×8 convolution to one score. InstanceNorm instead of BatchNorm keeps the gradient penalty per-sample. |
| Latents | 512-d Gaussian, projected to radius √512 before decoding |

```
mars-surface-gan/
├── src/mars_gan/
│   ├── models.py        # generator and critic
│   ├── pipeline.py      # MarsGAN: sampling, blown-out filter, video frames
│   ├── video.py         # periodic spline latent loops, video writing
│   ├── data.py          # training images and augmentation
│   ├── train_utils.py   # gradient penalty
│   ├── weights.py       # Hub / local weight loading
│   └── cli/             # mars-{generate,video,prepare,train,export}
├── scripts/
│   ├── download_mastcam.py
│   └── make_readme_assets.py
├── huggingface/README.md  # model card for the Hub repo
└── tests/
```

## Limitations

- The model makes close-up ground texture, not landscapes with a horizon, because of the rotated crops it was trained on.
- Some samples show a faint checkerboard pattern, a known side effect of PixelShuffle upsampling.
- The training set is small (1,202 photos from one stretch of Curiosity's traverse), so the variety of terrain is limited.

## License and credits

The code and the weights are MIT licensed (see [LICENSE](LICENSE)).
The training images are Curiosity Mastcam data courtesy of **NASA/JPL-Caltech/MSSS**, obtained from the [NASA Planetary Data System](https://pds-imaging.jpl.nasa.gov/).
The real images in `assets/real_vs_generated.jpg` are crops of those photos.

Built as part of the final project for ECS7022 Computational Creativity at Queen Mary University of London.
The method follows WGAN-GP (Gulrajani et al., 2017) with a sub-pixel convolution generator (Shi et al., 2016).
