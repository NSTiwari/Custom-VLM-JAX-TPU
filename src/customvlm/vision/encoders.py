"""Loads a pretrained, frozen Flax vision encoder + its HF image processor.

All four supported architectures (CLIP/ViT/DINOv2/BEiT) are plain ViT-style
transformers whose `last_hidden_state` is `[CLS, patch_1, ..., patch_N]`, so a
single code path covers all of them: run the model, drop the CLS token, and
report the remaining patch count + hidden size to the caller.
"""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from transformers import (
    AutoImageProcessor,
    FlaxBeitModel,
    FlaxCLIPVisionModel,
    FlaxDinov2Model,
    FlaxViTModel,
)

from customvlm.registry import VISION_ENCODERS

_MODEL_CLASSES = {
    "clip": FlaxCLIPVisionModel,
    "vit": FlaxViTModel,
    "dinov2": FlaxDinov2Model,
    "beit": FlaxBeitModel,
}


@dataclass
class VisionEncoder:
    architecture: str
    module: Any  # the underlying flax.linen.Module (model.module)
    params: Any  # frozen params pytree, dtype == dtype_frozen
    image_processor: Any
    hidden_size: int
    num_patches: int

    def encode(self, pixel_values: jnp.ndarray, params=None) -> jnp.ndarray:
        """pixel_values: (B, C, H, W) (the HF image processor's channel-first
        output) -> patch embeddings (B, num_patches, hidden_size). Flax's
        `nn.Conv`-based patch embedding expects channel-last, hence the transpose.

        `params` defaults to `self.params`, but callers that jit a function
        spanning this call should pass it explicitly (see `model.py`) so JAX
        traces these frozen weights as an ordinary argument rather than baking
        them into the traced function as Python-closure constants -- XLA's
        constant-folding pass otherwise wastes real compile time trying to
        pre-fold ops (e.g. large transposes) over them.
        """
        params = self.params if params is None else params
        pixel_values = jnp.transpose(pixel_values, (0, 2, 3, 1))
        outputs = self.module.apply({"params": params}, pixel_values, deterministic=True)
        last_hidden_state = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return last_hidden_state[:, 1:, :]  # drop [CLS]


def load_vision_encoder(name: str, dtype: jnp.dtype = jnp.bfloat16) -> VisionEncoder:
    if name not in VISION_ENCODERS:
        raise ValueError(f"Unknown vision encoder '{name}'. Options: {sorted(VISION_ENCODERS)}")
    spec = VISION_ENCODERS[name]
    model_cls = _MODEL_CLASSES[spec.architecture]

    print(f"[vision] loading image processor for {spec.checkpoint}...", flush=True)
    image_processor = AutoImageProcessor.from_pretrained(spec.checkpoint)
    print(f"[vision] loading+converting {model_cls.__name__} from {spec.checkpoint} (from_pt=True)...", flush=True)
    model = model_cls.from_pretrained(spec.checkpoint, from_pt=True, dtype=dtype)
    print("[vision] done.", flush=True)

    hidden_size = model.config.hidden_size
    image_size = model.config.image_size
    patch_size = model.config.patch_size
    num_patches = (image_size // patch_size) ** 2

    return VisionEncoder(
        architecture=spec.architecture,
        module=model.module,
        params=model.params,
        image_processor=image_processor,
        hidden_size=hidden_size,
        num_patches=num_patches,
    )
