"""Residual-stream steering hook: h <- h + alpha * resid_norm[l] * unit(v) at the output of block l,
applied at every position (prompt and generated tokens)."""
import contextlib
import torch
from common import decoder_layers


@contextlib.contextmanager
def steering(model, layer, vector, alpha, resid_norm):
    v = vector.to(model.device, torch.float32)
    delta = (alpha * float(resid_norm) * v / v.norm()).to(model.dtype)

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + delta,) + tuple(out[1:])
        return out + delta

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def sparse_random(d, k=32, seed=0):
    """Ardoin-style sparse random direction: k random coordinates with random signs."""
    g = torch.Generator().manual_seed(seed)
    v = torch.zeros(d)
    idx = torch.randperm(d, generator=g)[:k]
    v[idx] = torch.randint(0, 2, (k,), generator=g).float() * 2 - 1
    return v


def dense_random(d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(d, generator=g)
