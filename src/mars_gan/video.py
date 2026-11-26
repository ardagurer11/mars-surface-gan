"""Looping latent paths and video writing."""

import numpy as np


def latent_loop(keyframes, num_frames):
    """Periodic cubic spline through (K, D) keyframes, sampled at num_frames points.

    Each point is projected back to radius sqrt(D) so every frame is a typical
    N(0, I) latent. Returns float32 (num_frames, D).
    """
    from scipy.interpolate import CubicSpline

    keys = np.vstack([keyframes, keyframes[:1]])
    spline = CubicSpline(np.linspace(0, 1, len(keys)), keys, bc_type="periodic")
    path = spline(np.linspace(0, 1, num_frames, endpoint=False))
    path = path / np.linalg.norm(path, axis=1, keepdims=True).clip(min=1e-8) * np.sqrt(keys.shape[1])
    return path.astype(np.float32)


def write_video(frames, path, fps=30):
    """Write uint8 RGB frames to an H.264 .mp4, or to an animated .gif."""
    import imageio.v2 as imageio

    if str(path).lower().endswith(".gif"):
        imageio.mimsave(path, [np.asarray(f) for f in frames], duration=1000 / fps, loop=0)
        return
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8,
                            pixelformat="yuv420p", macro_block_size=16) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
