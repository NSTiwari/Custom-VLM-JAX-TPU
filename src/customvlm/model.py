"""Wires the frozen vision encoder, trainable projector, and frozen language
decoder together. This is the single place that knows how an image and a
prompt turn into logits, so both `train.py` and `generate.py` share it.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from customvlm.constants import IGNORE_INDEX
from customvlm.language.decoders import load_language_decoder, LanguageDecoder
from customvlm.projector import MLPProjector
from customvlm.vision.encoders import load_vision_encoder, VisionEncoder


@dataclass
class VLM:
    vision_encoder: VisionEncoder
    language_decoder: LanguageDecoder
    projector: MLPProjector


def build_vlm(
    vision_name: str,
    language_name: str,
    projector_hidden_dim: int,
    dtype_frozen: jnp.dtype,
    projector_dtype: jnp.dtype = jnp.float32,
) -> VLM:
    vision_encoder = load_vision_encoder(vision_name, dtype=dtype_frozen)
    language_decoder = load_language_decoder(language_name, dtype=dtype_frozen)
    projector = MLPProjector(
        output_dim=language_decoder.hidden_size, hidden_dim=projector_hidden_dim, dtype=projector_dtype
    )
    return VLM(vision_encoder=vision_encoder, language_decoder=language_decoder, projector=projector)


def init_projector_params(vlm: VLM, rng: jax.Array):
    dummy_patches = jnp.zeros((1, vlm.vision_encoder.num_patches, vlm.vision_encoder.hidden_size), jnp.float32)
    variables = vlm.projector.init(rng, dummy_patches)
    return variables["params"]


def merge_image_text_embeds(text_embeds: jnp.ndarray, image_embeds: jnp.ndarray, num_patches: int) -> jnp.ndarray:
    """Overwrites the first `num_patches` positions of `text_embeds` (which hold
    placeholder-token embeddings, see `data/prompts.py`) with the projected
    vision embeddings. A static slice keeps this jit-friendly.
    """
    return text_embeds.at[:, :num_patches, :].set(image_embeds.astype(text_embeds.dtype))


def frozen_params(vlm: VLM) -> dict:
    """The vision encoder's and language decoder's frozen weight pytrees,
    bundled together. Pass this explicitly into `compute_logits`/`compute_loss`
    inside any `jax.jit`-wrapped call (see `train.py`/`generate.py`) instead of
    letting them be captured as closure constants -- see the note on
    `VisionEncoder.encode` for why that matters.
    """
    return {"vision": vlm.vision_encoder.params, "language": vlm.language_decoder.params}


def compute_logits(
    vlm: VLM,
    projector_params,
    pixel_values: jnp.ndarray,
    input_ids: jnp.ndarray,
    attention_mask: jnp.ndarray,
    position_ids: jnp.ndarray,
    num_patches: int,
    frozen=None,
) -> jnp.ndarray:
    frozen = frozen_params(vlm) if frozen is None else frozen

    image_patch_embeds = vlm.vision_encoder.encode(pixel_values, params=frozen["vision"])
    projected = vlm.projector.apply({"params": projector_params}, image_patch_embeds)

    text_embeds = vlm.language_decoder.embed_text(input_ids, params=frozen["language"])
    merged_embeds = merge_image_text_embeds(text_embeds, projected, num_patches)

    outputs = vlm.language_decoder.forward(merged_embeds, attention_mask, position_ids, params=frozen["language"])
    return outputs.logits


def compute_loss(
    vlm: VLM,
    projector_params,
    pixel_values: jnp.ndarray,
    input_ids: jnp.ndarray,
    labels: jnp.ndarray,
    attention_mask: jnp.ndarray,
    position_ids: jnp.ndarray,
    num_patches: int,
    frozen=None,
) -> jnp.ndarray:
    logits = compute_logits(
        vlm, projector_params, pixel_values, input_ids, attention_mask, position_ids, num_patches, frozen=frozen
    )

    # standard next-token shift: logits at position t predict the token at t+1
    shift_logits = logits[:, :-1, :].astype(jnp.float32)
    shift_labels = labels[:, 1:]

    loss_mask = shift_labels != IGNORE_INDEX
    safe_labels = jnp.where(loss_mask, shift_labels, 0)

    log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
    token_nll = -jnp.take_along_axis(log_probs, safe_labels[..., None], axis=-1)[..., 0]

    return jnp.sum(token_nll * loss_mask) / jnp.maximum(jnp.sum(loss_mask), 1)
