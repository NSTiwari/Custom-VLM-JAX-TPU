"""Greedy/sampling caption generation for a trained connector.

No KV-cache: each decoding step re-runs the full forward pass over a
fixed-length, right-padded sequence and reads the logits at the last real
position. That keeps this file small and keeps every step's shape identical
(one jit compilation, reused for the whole loop) at the cost of being
O(max_new_tokens) full forward passes instead of O(1) incremental ones --
an acceptable trade for the short captions this project generates.

Usage:
    python -m customvlm.generate --config configs/default.yaml \
        --checkpoint checkpoints/default --image path/to/image.jpg
"""

import argparse

import jax
import jax.numpy as jnp
from PIL import Image

from customvlm.data.prompts import build_generation_prefix
from customvlm.model import VLM, build_vlm, compute_logits, frozen_params, init_projector_params
from customvlm.train import TrainState, add_override_args, apply_overrides, build_optimizer, load_config
from customvlm.utils.checkpoint import restore as restore_checkpoint
from customvlm.utils.partitioning import resolve_dtype


def make_logits_step(vlm: VLM, num_patches: int):
    # `frozen` is passed as an explicit jit argument rather than closed over --
    # see the comment in train.py's train_step for why that matters for compile time.
    def logits_fn(params, frozen, pixel_values, input_ids, attention_mask, position_ids):
        return compute_logits(
            vlm, params, pixel_values, input_ids, attention_mask, position_ids, num_patches, frozen=frozen
        )

    return jax.jit(logits_fn)


def banned_next_tokens(generated: list[int], n: int) -> set[int]:
    """Tokens that would complete an n-gram already present in `generated`."""
    if n < 2 or len(generated) < n - 1:
        return set()
    prefix = tuple(generated[len(generated) - (n - 1) :])
    return {
        generated[i + n - 1]
        for i in range(len(generated) - n + 1)
        if tuple(generated[i : i + n - 1]) == prefix
    }


def generate(
    vlm: VLM,
    projector_params,
    pixel_values: jnp.ndarray,
    prompt_template: str,
    max_text_len: int,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 1.0,
    rng: jax.Array | None = None,
    no_repeat_ngram_size: int = 3,
    logits_step=None,
) -> str:
    tokenizer = vlm.language_decoder.tokenizer
    num_patches = vlm.vision_encoder.num_patches
    seq_len = num_patches + max_text_len

    input_ids, attention_mask, prompt_len = build_generation_prefix(
        tokenizer, vlm.language_decoder.image_token_id, num_patches, prompt_template, max_text_len
    )
    input_ids = jnp.array([input_ids], dtype=jnp.int32)
    attention_mask = jnp.array([attention_mask], dtype=jnp.int32)
    position_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (1, seq_len))

    if logits_step is None:
        logits_step = make_logits_step(vlm, num_patches)
    frozen = frozen_params(vlm)

    cur_len = prompt_len
    eos_id = tokenizer.eos_token_id
    n_steps = min(max_new_tokens, seq_len - cur_len)
    generated: list[int] = []
    for _ in range(n_steps):
        logits = logits_step(projector_params, frozen, pixel_values, input_ids, attention_mask, position_ids)
        next_token_logits = logits[:, cur_len - 1, :]

        banned = banned_next_tokens(generated, no_repeat_ngram_size)
        if banned:
            next_token_logits = next_token_logits.at[:, jnp.array(sorted(banned))].set(-jnp.inf)

        if do_sample:
            rng, sub_rng = jax.random.split(rng)
            next_token = jax.random.categorical(sub_rng, next_token_logits / temperature, axis=-1)
        else:
            next_token = jnp.argmax(next_token_logits, axis=-1)

        input_ids = input_ids.at[:, cur_len].set(next_token)
        attention_mask = attention_mask.at[:, cur_len].set(1)
        generated.append(int(next_token[0]))
        cur_len += 1

        if int(next_token[0]) == eos_id:
            break

    generated_ids = input_ids[0, prompt_len:cur_len].tolist()
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


class Captioner:
    """Holds a loaded model so many images can be captioned without reloading.

    Loading and compiling takes much longer than one caption, so build this
    once (see `load_captioner`) and call it for each image.
    """

    def __init__(self, vlm: VLM, projector_params, cfg: dict):
        self.vlm = vlm
        self.projector_params = projector_params
        self.cfg = cfg
        self._logits_step = make_logits_step(vlm, vlm.vision_encoder.num_patches)

    def __call__(self, image) -> str:
        """`image` is a file path or a PIL image."""
        if not hasattr(image, "convert"):
            image = Image.open(image)
        image = image.convert("RGB")
        pixel_values = self.vlm.vision_encoder.image_processor(images=image, return_tensors="np")["pixel_values"]
        gen_cfg = self.cfg["generate"]
        return generate(
            self.vlm,
            self.projector_params,
            jnp.asarray(pixel_values),
            self.cfg["prompt_template"],
            self.cfg["max_text_len"],
            gen_cfg["max_new_tokens"],
            do_sample=gen_cfg["do_sample"],
            temperature=gen_cfg["temperature"],
            rng=jax.random.PRNGKey(0),
            no_repeat_ngram_size=gen_cfg.get("no_repeat_ngram_size", 3),
            logits_step=self._logits_step,
        )

    def load_projector(self, checkpoint_dir, step=None) -> "Captioner":
        """Replaces the projector with the trained weights in `checkpoint_dir` (the latest step unless `step` is given)."""
        # Restore into a dummy TrainState matching what train.py saved: `tx` is a static (non-pytree) field, so only
        # `params`/`opt_state`'s array structure needs to line up -- the schedule/hyperparams used here don't have to
        # match what training used.
        dummy_optimizer = build_optimizer(self.cfg["train"], num_train_steps=1)
        dummy_state = TrainState.create(apply_fn=None, params=self.projector_params, tx=dummy_optimizer)
        self.projector_params = restore_checkpoint(checkpoint_dir, target=dummy_state, step=step).params
        return self


def load_untrained_captioner(vision=None, language=None, config="configs/default.yaml") -> Captioner:
    """Loads the frozen models with a randomly initialised projector, as they are before any training.

    Without a trained projector the language model gets noise where the image should be. Call
    `captioner.load_projector(...)` afterwards to put the trained weights in without reloading the models.
    """
    args = argparse.Namespace(vision=vision, language=language)
    cfg = apply_overrides(load_config(config), args)
    vlm = build_vlm(
        cfg["vision_encoder"],
        cfg["language_decoder"],
        cfg["projector"]["hidden_dim"],
        resolve_dtype(cfg["dtype_frozen"]),
        projector_dtype=resolve_dtype(cfg["projector"]["dtype"]),
    )
    return Captioner(vlm, init_projector_params(vlm, jax.random.PRNGKey(0)), cfg)


def load_captioner(vision=None, language=None, checkpoint=None, step=None, config="configs/default.yaml") -> Captioner:
    """Loads the frozen models and a trained projector once.

    `checkpoint` defaults to checkpoints/{vision}_{language}.
    """
    captioner = load_untrained_captioner(vision, language, config)
    return captioner.load_projector(checkpoint or captioner.cfg["train"]["output_dir"], step)


def main():
    parser = argparse.ArgumentParser()
    add_override_args(parser)
    parser.add_argument("--checkpoint", help="checkpoint folder (default: checkpoints/{vision}_{language})")
    parser.add_argument("--step", type=int, default=None, help="Checkpoint step to load; defaults to latest")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    captioner = load_captioner(args.vision, args.language, args.checkpoint, args.step, args.config)
    print(captioner(args.image))


if __name__ == "__main__":
    main()
