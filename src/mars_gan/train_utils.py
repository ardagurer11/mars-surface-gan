"""Training helpers."""

import torch


def gradient_penalty(critic, real, fake):
    """(||grad_x critic(x_hat)||_2 - 1)^2 on random interpolates x_hat (Gulrajani et al., 2017)."""
    alpha = torch.rand(real.size(0), 1, 1, 1, device=real.device)
    mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = critic(mixed)
    grad = torch.autograd.grad(outputs=scores, inputs=mixed, grad_outputs=torch.ones_like(scores),
                               create_graph=True, retain_graph=True)[0]
    norm = torch.sqrt(grad.flatten(1).pow(2).sum(dim=1) + 1e-12)
    return ((norm - 1) ** 2).mean()
