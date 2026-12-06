"""A Flax SigLIP / SigLIP 2 vision tower that loads the Hugging Face weights.

transformers has no Flax SigLIP: version 4.46 ships SigLIP in PyTorch only and has no SigLIP 2 at all. The
fixed-resolution checkpoints of both (`google/siglip-base-patch16-224`, `google/siglip2-base-patch16-224`) share one
vision architecture, a plain pre-norm ViT, so a single module covers both. It mirrors `SiglipVisionTransformer`:

    patch embedding (conv) + learned position embedding  ->  N x [LN, self-attention, LN, MLP]  ->  post LayerNorm

Unlike CLIP or ViT there is no [CLS] token, so all 196 outputs are patch embeddings. The attention-pooling head used
for retrieval is not needed here and is not loaded.
"""

from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from transformers.modeling_flax_outputs import FlaxBaseModelOutput

from customvlm.utils.weights import check_param_shapes, read_safetensors


class _Attention(nn.Module):
    num_heads: int
    dtype: Any

    @nn.compact
    def __call__(self, x):
        batch, length, dim = x.shape
        head_dim = dim // self.num_heads
        split = lambda t: t.reshape(batch, length, self.num_heads, head_dim)  # noqa: E731
        q = split(nn.Dense(dim, dtype=self.dtype, name="q_proj")(x))
        k = split(nn.Dense(dim, dtype=self.dtype, name="k_proj")(x))
        v = split(nn.Dense(dim, dtype=self.dtype, name="v_proj")(x))
        scores = jnp.einsum("blhd,bmhd->bhlm", q, k) * head_dim**-0.5
        weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(self.dtype)
        out = jnp.einsum("bhlm,bmhd->blhd", weights, v).reshape(batch, length, dim)
        return nn.Dense(dim, dtype=self.dtype, name="out_proj")(out)


class _MLP(nn.Module):
    hidden_size: int
    intermediate_size: int
    dtype: Any

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.intermediate_size, dtype=self.dtype, name="fc1")(x)
        x = jax.nn.gelu(x, approximate=True)  # "gelu_pytorch_tanh"
        return nn.Dense(self.hidden_size, dtype=self.dtype, name="fc2")(x)


class _Layer(nn.Module):
    hidden_size: int
    intermediate_size: int
    num_heads: int
    eps: float
    dtype: Any

    @nn.compact
    def __call__(self, x):
        h = nn.LayerNorm(epsilon=self.eps, dtype=self.dtype, name="layer_norm1")(x)
        x = x + _Attention(self.num_heads, self.dtype, name="self_attn")(h)
        h = nn.LayerNorm(epsilon=self.eps, dtype=self.dtype, name="layer_norm2")(x)
        return x + _MLP(self.hidden_size, self.intermediate_size, self.dtype, name="mlp")(h)


class SiglipVisionTower(nn.Module):
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    patch_size: int
    num_positions: int
    eps: float
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, pixel_values, deterministic: bool = True):
        """pixel_values: (B, H, W, C), channels last -> last_hidden_state (B, num_positions, hidden_size)."""
        x = nn.Conv(
            self.hidden_size, (self.patch_size, self.patch_size), strides=(self.patch_size, self.patch_size),
            padding="VALID", dtype=self.dtype, name="patch_embedding",
        )(pixel_values)
        batch, rows, cols, dim = x.shape
        if rows * cols != self.num_positions:
            raise ValueError(f"This SigLIP checkpoint expects {self.num_positions} patches, got {rows * cols}; use a 224 px image.")
        x = x.reshape(batch, rows * cols, dim)
        position = self.param("position_embedding", nn.initializers.zeros, (self.num_positions, dim))
        x = x + position.astype(self.dtype)[None]
        for i in range(self.num_layers):
            x = _Layer(self.hidden_size, self.intermediate_size, self.num_heads, self.eps, self.dtype, name=f"layers_{i}")(x)
        x = nn.LayerNorm(epsilon=self.eps, dtype=self.dtype, name="post_layernorm")(x)
        return FlaxBaseModelOutput(last_hidden_state=x)


def _convert(tensors, num_layers: int, dtype) -> dict:
    """Maps Hugging Face SigLIP vision tensors (name -> float32 array) onto this module's parameter tree."""
    cast = lambda a: jnp.asarray(a, dtype=dtype)  # noqa: E731
    dense = lambda p: {"kernel": cast(tensors[p + ".weight"].T), "bias": cast(tensors[p + ".bias"])}  # noqa: E731
    norm = lambda p: {"scale": cast(tensors[p + ".weight"]), "bias": cast(tensors[p + ".bias"])}  # noqa: E731
    v = "vision_model."
    params = {
        # PyTorch conv weights are (out, in, kh, kw); Flax wants (kh, kw, in, out).
        "patch_embedding": {
            "kernel": cast(tensors[v + "embeddings.patch_embedding.weight"].transpose(2, 3, 1, 0)),
            "bias": cast(tensors[v + "embeddings.patch_embedding.bias"]),
        },
        "position_embedding": cast(tensors[v + "embeddings.position_embedding.weight"]),
        "post_layernorm": norm(v + "post_layernorm"),
    }
    for i in range(num_layers):
        p = f"{v}encoder.layers.{i}."
        params[f"layers_{i}"] = {
            "layer_norm1": norm(p + "layer_norm1"),
            "layer_norm2": norm(p + "layer_norm2"),
            "self_attn": {name: dense(p + "self_attn." + name) for name in ("q_proj", "k_proj", "v_proj", "out_proj")},
            "mlp": {"fc1": dense(p + "mlp.fc1"), "fc2": dense(p + "mlp.fc2")},
        }
    return params


def load_siglip(checkpoint: str, dtype=jnp.bfloat16):
    """Loads a SigLIP or SigLIP 2 vision tower. Returns (module, params, vision config)."""
    from huggingface_hub import hf_hub_download
    from transformers import SiglipVisionConfig

    config = SiglipVisionConfig.from_pretrained(checkpoint)
    if config.hidden_act != "gelu_pytorch_tanh":
        raise ValueError(f"Unsupported SigLIP activation '{config.hidden_act}'.")
    module = SiglipVisionTower(
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_layers=config.num_hidden_layers,
        num_heads=config.num_attention_heads,
        patch_size=config.patch_size,
        num_positions=(config.image_size // config.patch_size) ** 2,
        eps=config.layer_norm_eps,
        dtype=dtype,
    )

    path = hf_hub_download(checkpoint, "model.safetensors")
    tensors = dict(read_safetensors(path, lambda k: k.startswith("vision_model.") and not k.startswith("vision_model.head.")))
    params = _convert(tensors, config.num_hidden_layers, dtype)

    side = config.image_size
    expected = jax.eval_shape(lambda: module.init(jax.random.PRNGKey(0), jnp.zeros((1, side, side, 3), dtype))["params"])
    check_param_shapes(params, expected, "SigLIP")
    return module, params, config
