"""A Flax Gemma 2 causal LM that accepts `inputs_embeds` and loads the Hugging Face weights.

transformers 4.46 has Flax Gemma but no Flax Gemma 2, so the model is written here as a port of
`transformers.models.gemma2.modeling_gemma2` (PyTorch, eager attention). What differs from Gemma 1:

  - four RMSNorms per layer (before and after both the attention and the MLP), each scaling by (1 + weight)
  - attention scores are soft-capped, tanh(score / cap) * cap, before the mask and softmax
  - the output logits are soft-capped the same way
  - the attention scale is query_pre_attn_scalar ** -0.5 instead of head_dim ** -0.5
  - every second layer (the even ones) only attends to the last `sliding_window` tokens
  - grouped-query attention, rotary embeddings, tied input/output embeddings

The module exposes the same two entry points as the patched Flax models in embeds_patch.py: `embed_text(input_ids)`
(token embeddings, already multiplied by sqrt(hidden_size)) and `__call__(inputs_embeds=..., ...)`, so the rest of
the code treats every language model alike. `python -m customvlm.utils.check_ports gemma2` compares it against the
PyTorch model.
"""

from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from transformers.modeling_flax_outputs import FlaxCausalLMOutput

from customvlm.utils.weights import check_param_shapes, read_safetensors

_MASK_VALUE = -1e30


class RMSNorm(nn.Module):
    eps: float

    @nn.compact
    def __call__(self, x):
        weight = self.param("weight", nn.initializers.zeros, (x.shape[-1],))
        xf = x.astype(jnp.float32)
        xf = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * (1.0 + weight.astype(jnp.float32))).astype(x.dtype)


def _rotary(position_ids, head_dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    freqs = position_ids[..., None].astype(jnp.float32) * inv_freq  # (B, L, head_dim / 2)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb)[:, :, None, :], jnp.sin(emb)[:, :, None, :]  # (B, L, 1, head_dim)


def _apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x.astype(jnp.float32) * cos + rotated.astype(jnp.float32) * sin).astype(x.dtype)


class Attention(nn.Module):
    config: Any
    dtype: Any

    @nn.compact
    def __call__(self, x, position_ids, allow):
        """x: (B, L, hidden); allow: boolean (B, 1, L, L), True where a query may attend to a key."""
        c = self.config
        heads, kv_heads, head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        batch, length, _ = x.shape
        dense = lambda features, name: nn.Dense(features, use_bias=c.attention_bias, dtype=self.dtype, name=name)  # noqa: E731
        q = dense(heads * head_dim, "q_proj")(x).reshape(batch, length, heads, head_dim)
        k = dense(kv_heads * head_dim, "k_proj")(x).reshape(batch, length, kv_heads, head_dim)
        v = dense(kv_heads * head_dim, "v_proj")(x).reshape(batch, length, kv_heads, head_dim)

        cos, sin = _rotary(position_ids, head_dim, c.rope_theta)
        q, k = _apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin)

        groups = heads // kv_heads  # grouped-query attention: each key/value head serves `groups` query heads
        k, v = jnp.repeat(k, groups, axis=2), jnp.repeat(v, groups, axis=2)

        scores = jnp.einsum("blhd,bmhd->bhlm", q, k).astype(jnp.float32) * (c.query_pre_attn_scalar**-0.5)
        if c.attn_logit_softcapping is not None:
            scores = jnp.tanh(scores / c.attn_logit_softcapping) * c.attn_logit_softcapping
        scores = jnp.where(allow, scores, _MASK_VALUE)
        weights = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
        out = jnp.einsum("bhlm,bmhd->blhd", weights, v).reshape(batch, length, heads * head_dim)
        return dense(c.hidden_size, "o_proj")(out)


class MLP(nn.Module):
    config: Any
    dtype: Any

    @nn.compact
    def __call__(self, x):
        c = self.config
        dense = lambda features, name: nn.Dense(features, use_bias=False, dtype=self.dtype, name=name)  # noqa: E731
        gate = dense(c.intermediate_size, "gate_proj")(x)
        up = dense(c.intermediate_size, "up_proj")(x)
        return dense(c.hidden_size, "down_proj")(jax.nn.gelu(gate, approximate=True) * up)  # "gelu_pytorch_tanh"


class DecoderLayer(nn.Module):
    config: Any
    dtype: Any

    @nn.compact
    def __call__(self, h, position_ids, allow):
        c = self.config
        x = RMSNorm(c.rms_norm_eps, name="input_layernorm")(h)
        x = Attention(c, self.dtype, name="self_attn")(x, position_ids, allow)
        h = h + RMSNorm(c.rms_norm_eps, name="post_attention_layernorm")(x)
        x = RMSNorm(c.rms_norm_eps, name="pre_feedforward_layernorm")(h)
        x = MLP(c, self.dtype, name="mlp")(x)
        return h + RMSNorm(c.rms_norm_eps, name="post_feedforward_layernorm")(x)


class Gemma2ForCausalLM(nn.Module):
    config: Any
    dtype: Any = jnp.bfloat16

    def setup(self):
        c = self.config
        self.embed_tokens = nn.Embed(c.vocab_size, c.hidden_size, dtype=self.dtype)
        self.layers = [DecoderLayer(c, self.dtype) for _ in range(c.num_hidden_layers)]
        self.norm = RMSNorm(c.rms_norm_eps)

    def embed_text(self, input_ids):
        """Token embeddings, scaled by sqrt(hidden_size) as Gemma does before the first layer."""
        embeds = self.embed_tokens(input_ids.astype("i4"))
        return embeds * jnp.asarray(self.config.hidden_size**0.5, dtype=embeds.dtype)

    def __call__(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, deterministic=True):
        c = self.config
        h = self.embed_text(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = h.shape
        if position_ids is None:
            position_ids = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length))

        allow = jnp.broadcast_to(jnp.tril(jnp.ones((length, length), bool)), (batch, 1, length, length))
        if attention_mask is not None:  # padding: keys that are padding are never attended to
            allow = allow & attention_mask.astype(bool)[:, None, None, :]
        index = jnp.arange(length)
        window = (index[:, None] - index[None, :]) < c.sliding_window
        sliding_allow = allow & window[None, None]

        for i, layer in enumerate(self.layers):
            h = layer(h, position_ids, sliding_allow if i % 2 == 0 else allow)
        h = self.norm(h)

        logits = self.embed_tokens.attend(h)  # tied output embedding
        if c.final_logit_softcapping is not None:
            logits = jnp.tanh(logits / c.final_logit_softcapping) * c.final_logit_softcapping
        return FlaxCausalLMOutput(logits=logits)


def _target(name: str, num_layers: int):
    """Hugging Face tensor name -> (path in this module's parameter tree, transpose?), or None to skip."""
    if name == "model.embed_tokens.weight":
        return ("embed_tokens", "embedding"), False
    if name == "model.norm.weight":
        return ("norm", "weight"), False
    if name == "lm_head.weight":
        return None  # tied to the input embedding
    parts = name.split(".")
    if len(parts) >= 5 and parts[:2] == ["model", "layers"] and parts[2].isdigit() and int(parts[2]) < num_layers:
        layer = f"layers_{parts[2]}"
        rest = parts[3:]
        if rest[-1] == "weight" and len(rest) == 2:  # input_layernorm.weight, ...
            return (layer, rest[0], "weight"), False
        if rest[-1] == "weight" and len(rest) == 3:  # self_attn.q_proj.weight, mlp.up_proj.weight, ...
            return (layer, rest[0], rest[1], "kernel"), True
    raise KeyError(f"Unexpected tensor in the Gemma 2 checkpoint: {name}")


def load_gemma2(checkpoint: str, dtype=jnp.bfloat16):
    """Loads Gemma 2 weights from the Hub. Returns (config, params)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint)
    if config.model_type != "gemma2":
        raise ValueError(f"{checkpoint} is a '{config.model_type}' model, not gemma2.")
    activation = getattr(config, "hidden_activation", None) or config.hidden_act
    if activation != "gelu_pytorch_tanh":
        raise ValueError(f"Unsupported Gemma 2 activation '{activation}'.")

    folder = snapshot_download(checkpoint, allow_patterns=["*.safetensors", "*.json"])
    import glob
    import os

    files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors weights found for {checkpoint}.")

    params = convert_gemma2((item for path in files for item in read_safetensors(path)), config.num_hidden_layers, dtype)
    check_gemma2_params(params, config, dtype)
    return config, params


def convert_gemma2(named_arrays, num_layers: int, dtype=jnp.bfloat16) -> dict:
    """Maps Hugging Face Gemma 2 tensors, an iterable of (name, float32 array), onto this module's parameter tree."""
    params: dict = {}
    for name, array in named_arrays:
        target = _target(name, num_layers)
        if target is None:
            continue
        keys, transpose = target
        node = params
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = jnp.asarray(array.T if transpose else array, dtype=dtype)
    return params


def check_gemma2_params(params: dict, config, dtype=jnp.bfloat16) -> None:
    """Raises if the converted parameters do not match the module's expected shapes."""
    module = Gemma2ForCausalLM(config=config, dtype=dtype)
    expected = jax.eval_shape(lambda: module.init(jax.random.PRNGKey(0), input_ids=jnp.zeros((1, 4), jnp.int32))["params"])
    check_param_shapes(params, expected, "Gemma 2")
