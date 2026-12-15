"""Inference-time interventions as PyTorch hooks. Nothing here changes or saves weights.

directional ablation   x' = x - alpha * (x . r_hat) r_hat      at every layer, every position, on the
                       residual stream entering each block AND on what attention and the MLP write back,
                       so the direction can never re-enter the stream (Arditi et al. 2024, Eq. 4).
activation addition    x' = x + coeff * r                      at one layer, every position (Eq. 3).

With alpha = 1 the ablation is equivalent to Labonne/Arditi "weight orthogonalisation"
(W_out <- W_out - r_hat r_hat^T W_out for the embedding, attention-out and MLP-out matrices),
but done on the fly, so no modified model is ever written to disk.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def _project_out(x: torch.Tensor, r_hat: torch.Tensor, alpha: float) -> torch.Tensor:
    r = r_hat.to(x.dtype)
    return x - alpha * (x @ r).unsqueeze(-1) * r


@contextmanager
def ablate(m, r_hat: torch.Tensor, alpha: float = 1.0):
    """Remove direction r_hat (unit vector, [d_model]) from the residual stream everywhere."""
    r_hat = (r_hat / r_hat.norm().clamp_min(1e-6)).to(m.device)
    handles = []

    def pre_hook(module, args, kwargs):
        if args:
            return (_project_out(args[0], r_hat, alpha), *args[1:]), kwargs
        kwargs["hidden_states"] = _project_out(kwargs["hidden_states"], r_hat, alpha)
        return args, kwargs

    def out_hook(module, args, output):
        if isinstance(output, tuple):
            return (_project_out(output[0], r_hat, alpha), *output[1:])
        return _project_out(output, r_hat, alpha)

    for layer in m.layers:
        handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(out_hook))
        handles.append(layer.mlp.register_forward_hook(out_hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def add(m, r: torch.Tensor, layer: int, coeff: float = 1.0):
    """Add the (un-normalised) difference-in-means vector r at one layer, every position."""
    r = (coeff * r).to(m.device)

    def pre_hook(module, args, kwargs):
        if args:
            return (args[0] + r.to(args[0].dtype), *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + r.to(kwargs["hidden_states"].dtype)
        return args, kwargs

    h = m.layers[layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()
