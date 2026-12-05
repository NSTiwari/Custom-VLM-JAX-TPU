"""Thin `inputs_embeds`-accepting subclasses of the 4 supported Flax causal LMs.

None of transformers==4.46.0's Flax causal LM modules (Gemma/Llama/GPT2/OPT)
accept `inputs_embeds` -- their `__call__` always does the token-embedding
lookup itself from `input_ids` (verified by reading each `modeling_flax_*.py`
at that pin). A LLaVA-style connector needs to splice projected image-patch
embeddings into the embedding sequence *before* the transformer body runs, so
each architecture gets a small subclass here that:

  - keeps the exact same `setup()` as the original (so a pretrained `params`
    pytree loads onto it completely unchanged, no key renaming needed),
  - adds an `embed(input_ids)` method that does *only* the token-identity
    embedding step (with each architecture's own scaling, e.g. Gemma's
    `sqrt(hidden_size)`), so the caller can embed the text portion, splice in
    image embeddings, and hand the merged sequence back in as `inputs_embeds`,
  - overrides `__call__` to skip the embedding lookup entirely when
    `inputs_embeds` is already given.

Positional embeddings (GPT2, OPT) are architecture-position-based, not
token-based, so they are always computed from `position_ids` over the *full*
merged sequence inside `__call__`, never inside `embed()`.

KV-cache / incremental decoding is intentionally not wired through here to
keep this patch small; `generate.py` re-runs the full forward pass per step,
which is fine for the short captions this project generates.
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from transformers.modeling_flax_outputs import (
    FlaxBaseModelOutput,
    FlaxBaseModelOutputWithPastAndCrossAttentions,
    FlaxCausalLMOutput,
    FlaxCausalLMOutputWithCrossAttentions,
)
from transformers.models.gemma.modeling_flax_gemma import (
    FlaxGemmaForCausalLMModule,
    FlaxGemmaModule,
)
from transformers.models.gpt2.modeling_flax_gpt2 import (
    FlaxGPT2LMHeadModule,
    FlaxGPT2Module,
)
from transformers.models.llama.modeling_flax_llama import (
    FlaxLlamaForCausalLMModule,
    FlaxLlamaModule,
)
from transformers.models.opt.modeling_flax_opt import (
    FlaxOPTDecoder,
    FlaxOPTForCausalLMModule,
    FlaxOPTModule,
)


# --------------------------------------------------------------------------- #
# Gemma
# --------------------------------------------------------------------------- #
class GemmaModuleWithEmbeds(FlaxGemmaModule):
    def embed(self, input_ids):
        embeds = self.embed_tokens(input_ids.astype("i4"))
        return embeds * (self.config.hidden_size**0.5)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)

        outputs = self.layers(
            inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            deterministic=deterministic,
            init_cache=False,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = self.norm(outputs[0])

        if output_hidden_states:
            all_hidden_states = outputs[1] + (hidden_states,)
            outputs = (hidden_states, all_hidden_states) + outputs[2:]
        else:
            outputs = (hidden_states,) + outputs[1:]

        if not return_dict:
            return tuple(v for v in outputs if v is not None)
        return FlaxBaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=outputs[1], attentions=None
        )


class GemmaForCausalLMModuleWithEmbeds(FlaxGemmaForCausalLMModule):
    def setup(self):
        self.model = GemmaModuleWithEmbeds(self.config, dtype=self.dtype)
        self.lm_head = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
        )

    def embed_text(self, input_ids):
        return self.model.embed(input_ids)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=deterministic,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        if self.config.tie_word_embeddings:
            shared_kernel = self.model.variables["params"]["embed_tokens"]["embedding"].T
            lm_logits = self.lm_head.apply({"params": {"kernel": shared_kernel}}, hidden_states)
        else:
            lm_logits = self.lm_head(hidden_states)

        if not return_dict:
            return (lm_logits,) + outputs[1:]
        return FlaxCausalLMOutput(
            logits=lm_logits, hidden_states=outputs.hidden_states, attentions=None
        )


# --------------------------------------------------------------------------- #
# Llama (also used for any ungated Llama-architecture checkpoint, e.g. TinyLlama)
# --------------------------------------------------------------------------- #
class LlamaModuleWithEmbeds(FlaxLlamaModule):
    def embed(self, input_ids):
        return self.embed_tokens(input_ids.astype("i4"))

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)

        outputs = self.layers(
            inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            deterministic=deterministic,
            init_cache=False,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = self.norm(outputs[0])

        if output_hidden_states:
            all_hidden_states = outputs[1] + (hidden_states,)
            outputs = (hidden_states, all_hidden_states) + outputs[2:]
        else:
            outputs = (hidden_states,) + outputs[1:]

        if not return_dict:
            return tuple(v for v in outputs if v is not None)
        return FlaxBaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=outputs[1], attentions=None
        )


class LlamaForCausalLMModuleWithEmbeds(FlaxLlamaForCausalLMModule):
    def setup(self):
        self.model = LlamaModuleWithEmbeds(self.config, dtype=self.dtype)
        self.lm_head = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
        )

    def embed_text(self, input_ids):
        return self.model.embed(input_ids)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=deterministic,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        if self.config.tie_word_embeddings:
            shared_kernel = self.model.variables["params"]["embed_tokens"]["embedding"].T
            lm_logits = self.lm_head.apply({"params": {"kernel": shared_kernel}}, hidden_states)
        else:
            lm_logits = self.lm_head(hidden_states)

        if not return_dict:
            return (lm_logits,) + outputs[1:]
        return FlaxCausalLMOutput(
            logits=lm_logits, hidden_states=outputs.hidden_states, attentions=None
        )


# --------------------------------------------------------------------------- #
# GPT-2
# --------------------------------------------------------------------------- #
class GPT2ModuleWithEmbeds(FlaxGPT2Module):
    def embed(self, input_ids):
        return self.wte(input_ids.astype("i4"))

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        position_embeds = self.wpe(position_ids.astype("i4"))

        hidden_states = self.dropout(inputs_embeds + position_embeds, deterministic=deterministic)
        outputs = self.h(
            hidden_states,
            attention_mask,
            None,
            None,
            deterministic=deterministic,
            init_cache=False,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = self.ln_f(outputs[0])

        if output_hidden_states:
            all_hidden_states = outputs[1] + (hidden_states,)
            outputs = (hidden_states, all_hidden_states) + outputs[2:]
        else:
            outputs = (hidden_states,) + outputs[1:]

        if not return_dict:
            return tuple(v for v in outputs if v is not None)
        return FlaxBaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=outputs[1],
            attentions=None,
            cross_attentions=None,
        )


class GPT2LMHeadModuleWithEmbeds(FlaxGPT2LMHeadModule):
    def setup(self):
        self.transformer = GPT2ModuleWithEmbeds(self.config, dtype=self.dtype)
        self.lm_head = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(stddev=self.config.initializer_range),
        )

    def embed_text(self, input_ids):
        return self.transformer.embed(input_ids)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        outputs = self.transformer(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=deterministic,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        if self.config.tie_word_embeddings:
            shared_kernel = self.transformer.variables["params"]["wte"]["embedding"].T
            lm_logits = self.lm_head.apply({"params": {"kernel": shared_kernel}}, hidden_states)
        else:
            lm_logits = self.lm_head(hidden_states)

        if not return_dict:
            return (lm_logits,) + outputs[1:]
        return FlaxCausalLMOutputWithCrossAttentions(
            logits=lm_logits, hidden_states=outputs.hidden_states, attentions=None, cross_attentions=None
        )


# --------------------------------------------------------------------------- #
# OPT
# --------------------------------------------------------------------------- #
class OPTDecoderWithEmbeds(FlaxOPTDecoder):
    def embed(self, input_ids):
        embeds = self.embed_tokens(input_ids)
        if self.project_in is not None:
            embeds = self.project_in(embeds)
        return embeds

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        positions = self.embed_positions(position_ids)
        hidden_states = inputs_embeds + positions

        hidden_state, all_hidden_states, _ = self.layers(
            hidden_states,
            attention_mask,
            deterministic=deterministic,
            init_cache=False,
            output_attentions=False,
            output_hidden_states=output_hidden_states,
        )

        if self.final_layer_norm is not None:
            hidden_state = self.final_layer_norm(hidden_state)
        if self.project_out is not None:
            hidden_state = self.project_out(hidden_state)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_state,)
            outputs = (hidden_state, all_hidden_states, None)
        else:
            outputs = (hidden_state, None, None)

        if not return_dict:
            return tuple(v for v in outputs if v is not None)
        return FlaxBaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_state, hidden_states=outputs[1], attentions=None, cross_attentions=None
        )


class OPTModuleWithEmbeds(FlaxOPTModule):
    def setup(self):
        self.decoder = OPTDecoderWithEmbeds(self.config, dtype=self.dtype)

    def embed(self, input_ids):
        return self.decoder.embed(input_ids)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=deterministic,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        if not return_dict:
            return decoder_outputs
        return FlaxBaseModelOutput(
            last_hidden_state=decoder_outputs.last_hidden_state,
            hidden_states=decoder_outputs.hidden_states,
            attentions=None,
        )


class OPTForCausalLMModuleWithEmbeds(FlaxOPTForCausalLMModule):
    def setup(self):
        self.model = OPTModuleWithEmbeds(config=self.config, dtype=self.dtype)
        self.lm_head = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=jax.nn.initializers.normal(self.config.init_std),
        )

    def embed_text(self, input_ids):
        return self.model.embed(input_ids)

    def __call__(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        deterministic=True,
        output_hidden_states=False,
        return_dict=True,
    ):
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            deterministic=deterministic,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        if self.config.tie_word_embeddings:
            shared_embedding = self.model.variables["params"]["decoder"]["embed_tokens"]["embedding"]
            lm_logits = self.lm_head.apply({"params": {"kernel": shared_embedding.T}}, hidden_states)
        else:
            lm_logits = self.lm_head(hidden_states)

        if not return_dict:
            return (lm_logits,) + outputs[1:]
        return FlaxCausalLMOutput(
            logits=lm_logits, hidden_states=outputs.hidden_states, attentions=None
        )


ARCH_TO_MODULE = {
    "gemma": GemmaForCausalLMModuleWithEmbeds,
    "llama": LlamaForCausalLMModuleWithEmbeds,
    "gpt2": GPT2LMHeadModuleWithEmbeds,
    "opt": OPTForCausalLMModuleWithEmbeds,
}
