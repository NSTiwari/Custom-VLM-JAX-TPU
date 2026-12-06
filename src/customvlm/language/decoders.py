"""Loads a pretrained, frozen Flax causal LM patched to accept `inputs_embeds`.

Weights are loaded through the *original* HF `FlaxXxxForCausalLM` class (so
`from_pretrained(..., from_pt=True)` does the normal PyTorch->Flax conversion),
then re-wrapped onto our `inputs_embeds`-accepting module from
`embeds_patch.py`, which has the identical `setup()` and therefore accepts the
exact same `params` pytree unchanged. Gemma 2 has no Flax class in transformers,
so it comes from `gemma2_flax.py`, which already accepts `inputs_embeds`.
"""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from transformers import (
    AutoTokenizer,
    FlaxGPT2LMHeadModel,
    FlaxLlamaForCausalLM,
    FlaxOPTForCausalLM,
)

from customvlm.language.embeds_patch import ARCH_TO_MODULE
from customvlm.registry import LANGUAGE_DECODERS

_MODEL_CLASSES = {
    "llama": FlaxLlamaForCausalLM,
    "gpt2": FlaxGPT2LMHeadModel,
    "opt": FlaxOPTForCausalLM,
}


@dataclass
class LanguageDecoder:
    architecture: str
    module: Any  # our inputs_embeds-accepting nn.Module (see embeds_patch.py)
    params: Any  # frozen params pytree, dtype == dtype_frozen
    tokenizer: Any
    hidden_size: int
    image_token_id: int  # existing vocab id reused as a placeholder marker for image slots

    def embed_text(self, input_ids: jnp.ndarray, params=None) -> jnp.ndarray:
        """input_ids: (B, T) -> token embeddings (B, T, hidden_size), pre-merge.

        See the note on `VisionEncoder.encode` re: the optional `params`
        override -- pass it explicitly inside jitted training/inference code.
        """
        params = self.params if params is None else params
        return self.module.apply({"params": params}, input_ids, method=self.module.embed_text)

    def forward(self, inputs_embeds: jnp.ndarray, attention_mask: jnp.ndarray, position_ids: jnp.ndarray, params=None):
        """Runs the frozen transformer body + lm_head on an already-merged embeds sequence."""
        params = self.params if params is None else params
        return self.module.apply(
            {"params": params},
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=True,
        )


def load_language_decoder(name: str, dtype: jnp.dtype = jnp.bfloat16) -> LanguageDecoder:
    if name not in LANGUAGE_DECODERS:
        raise ValueError(f"Unknown language decoder '{name}'. Options: {sorted(LANGUAGE_DECODERS)}")
    spec = LANGUAGE_DECODERS[name]

    print(f"[language] loading tokenizer for {spec.checkpoint}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(spec.checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if spec.architecture == "gemma2":
        # No Flax Gemma 2 exists in transformers, so this repository ships its own (see gemma2_flax.py).
        from customvlm.language.gemma2_flax import Gemma2ForCausalLM, load_gemma2

        print(f"[language] loading Gemma 2 weights from {spec.checkpoint}...", flush=True)
        config, params = load_gemma2(spec.checkpoint, dtype)
        print("[language] done loading base model.", flush=True)
        # Gemma expects <bos> before the text; like PaliGemma, it goes right after the image slots.
        tokenizer.bos_after_image = True
        module = Gemma2ForCausalLM(config=config, dtype=dtype)
    else:
        model_cls = _MODEL_CLASSES[spec.architecture]
        print(f"[language] loading+converting {model_cls.__name__} from {spec.checkpoint} (from_pt=True)...", flush=True)
        model = model_cls.from_pretrained(spec.checkpoint, from_pt=True, dtype=dtype)
        print("[language] done loading base model.", flush=True)
        config, params = model.config, model.params
        module = ARCH_TO_MODULE[spec.architecture](config=config, dtype=dtype)

    # Any existing vocab id works as the image-slot marker: merge_image_text_embeds
    # fully overwrites the embedding at those positions, so the marker's own
    # embedding value is never actually used.
    image_token_id = tokenizer.pad_token_id

    return LanguageDecoder(
        architecture=spec.architecture,
        module=module,
        params=params,
        tokenizer=tokenizer,
        hidden_size=config.hidden_size,
        image_token_id=image_token_id,
    )
