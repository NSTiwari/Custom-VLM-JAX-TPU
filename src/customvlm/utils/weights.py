"""Helpers for the models written in this repository (SigLIP, Gemma 2), which load Hugging Face weights directly.

transformers' own Flax classes convert PyTorch weights for the other models. For these two there is no Flax class,
so the safetensors files are read here, one tensor at a time, and the result is checked against the module's
parameter shapes before anything is trained.
"""

from typing import Callable, Iterator

import numpy as np
from flax.traverse_util import flatten_dict


def read_safetensors(path: str, wanted: Callable[[str], bool] = lambda key: True) -> Iterator[tuple[str, np.ndarray]]:
    """Yields (name, float32 array) for each tensor in a safetensors file that `wanted` accepts.

    PyTorch is used to read the file because numpy cannot hold bfloat16 (Gemma's weights are stored in it).
    """
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            if wanted(key):
                yield key, f.get_tensor(key).to(torch.float32).numpy()


def check_param_shapes(params: dict, expected: dict, what: str) -> None:
    """Raises a readable error if `params` and the module's expected parameter shapes differ."""
    have = {k: tuple(v.shape) for k, v in flatten_dict(params).items()}
    want = {k: tuple(v.shape) for k, v in flatten_dict(expected).items()}
    missing = sorted("/".join(k) for k in want.keys() - have.keys())
    extra = sorted("/".join(k) for k in have.keys() - want.keys())
    wrong = sorted(f"{'/'.join(k)}: got {have[k]}, expected {want[k]}" for k in want.keys() & have.keys() if have[k] != want[k])
    if missing or extra or wrong:
        parts = []
        for label, items in (("missing", missing), ("unexpected", extra), ("wrong shape", wrong)):
            if items:
                parts.append(f"{label} ({len(items)}): " + "; ".join(items[:5]) + (" ..." if len(items) > 5 else ""))
        raise ValueError(f"The converted {what} weights do not match the model. " + " | ".join(parts))
