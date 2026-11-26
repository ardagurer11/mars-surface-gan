"""Load generator weights from the Hugging Face Hub, a .safetensors file or a training checkpoint."""

import os

import torch

DEFAULT_REPO_ID = "ardagurer/mars_surface_wgan_gp"
WEIGHTS_NAME = "model.safetensors"      # generator only, ~0.57 GB
CHECKPOINT_NAME = "mars_latest.pt"      # full training checkpoint, ~3.8 GB (fallback, and for resuming)


def resolve_weights(source=DEFAULT_REPO_ID, revision=None):
    """Local path for a file, a folder holding model.safetensors, or a Hub repo id.

    For a Hub repo the generator-only model.safetensors is preferred; repos
    that only hold the training checkpoint fall back to mars_latest.pt.
    """
    if os.path.isfile(source):
        return source
    if os.path.isdir(source):
        for name in (WEIGHTS_NAME, CHECKPOINT_NAME):
            if os.path.isfile(os.path.join(source, name)):
                return os.path.join(source, name)
        raise FileNotFoundError(f"No {WEIGHTS_NAME} or {CHECKPOINT_NAME} in {source}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        return hf_hub_download(repo_id=source, filename=WEIGHTS_NAME, revision=revision)
    except EntryNotFoundError:
        return hf_hub_download(repo_id=source, filename=CHECKPOINT_NAME, revision=revision)


def dedupe_state_dict(state):
    """Drop the `upsample.*` aliases.

    In each ResBlock `upsample` is also `conv[0]`, so every upsampling weight
    appears under two names. safetensors refuses shared tensors, so the
    release stores only the `conv.0.*` copy.
    """
    return {k: v for k, v in state.items() if ".upsample." not in k}


def restore_aliases(state):
    """Re-add `upsample.*` keys from their `conv.0.*` twins (inverse of dedupe_state_dict)."""
    state = dict(state)
    for k in list(state):
        if k.startswith("res_layers.") and ".conv.0." in k:
            state.setdefault(k.replace(".conv.0.", ".upsample.", 1), state[k])
    return state


def load_generator_state_dict(path):
    """Generator state dict from model.safetensors or a training checkpoint (.pt)."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return restore_aliases(load_file(path))
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return ckpt["state_dict_gen"] if isinstance(ckpt, dict) and "state_dict_gen" in ckpt else ckpt
