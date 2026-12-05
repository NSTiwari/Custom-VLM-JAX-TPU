"""Stage-1 LLaVA-style connector pretraining: vision encoder and language
decoder are frozen; only the MLP projector (and its AdamW state) is trained.

Usage:
    python -m customvlm.train --config configs/default.yaml
    python -m customvlm.train --vision clip --language gpt2 --num-examples 2000 --epochs 2
"""

import argparse
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import yaml
from flax.training import train_state

from customvlm.data.dataset import iter_batches
from customvlm.registry import LANGUAGE_DECODERS, VISION_ENCODERS
from customvlm.model import VLM, build_vlm, compute_loss, frozen_params, init_projector_params
from customvlm.utils.checkpoint import save as save_checkpoint
from customvlm.utils.partitioning import replicate, resolve_dtype, shard_batch_for_pmap, unreplicate


class TrainState(train_state.TrainState):
    pass


def make_train_step(vlm: VLM, num_patches: int):
    def loss_fn(params, frozen, batch):
        return compute_loss(
            vlm,
            params,
            batch["pixel_values"],
            batch["input_ids"],
            batch["labels"],
            batch["attention_mask"],
            batch["position_ids"],
            num_patches,
            frozen=frozen,
        )

    @jax.jit
    def train_step(state: TrainState, frozen: dict, batch: dict):
        # `frozen` (the vision encoder's + language decoder's frozen weights) is
        # passed in as an ordinary jit argument rather than closed over, so XLA
        # traces it as a runtime input instead of a compile-time constant --
        # closing over it instead made XLA's constant-folding pass try to
        # pre-fold ops (e.g. the tied lm_head embedding transpose) over the
        # ~100M+ frozen values, which cost minutes of extra compile time.
        loss, grads = jax.value_and_grad(loss_fn)(state.params, frozen, batch)
        state = state.apply_gradients(grads=grads)
        return state, loss

    return train_step


def make_pmap_train_step(vlm: VLM, num_patches: int):
    """Data-parallel variant of `make_train_step`: shards the batch across all
    local devices, broadcasts `frozen` to every device (via `in_axes=None`,
    since it's the same on every device rather than batch-sharded), averages
    gradients across devices with `pmean`, and applies the identical averaged
    update on every replica.
    """

    def loss_fn(params, frozen, batch):
        return compute_loss(
            vlm,
            params,
            batch["pixel_values"],
            batch["input_ids"],
            batch["labels"],
            batch["attention_mask"],
            batch["position_ids"],
            num_patches,
            frozen=frozen,
        )

    def train_step(state: TrainState, frozen: dict, batch: dict):
        loss, grads = jax.value_and_grad(loss_fn)(state.params, frozen, batch)
        grads = jax.lax.pmean(grads, axis_name="batch")
        loss = jax.lax.pmean(loss, axis_name="batch")
        state = state.apply_gradients(grads=grads)
        return state, loss

    return jax.pmap(train_step, axis_name="batch", in_axes=(0, None, 0))


def build_optimizer(train_cfg: dict, num_train_steps: int):
    # optax's `decay_steps` is the *total* schedule length including warmup
    # (it internally computes the cosine phase as `decay_steps - warmup_steps`),
    # so pass num_train_steps itself, floored to be at least one step past
    # warmup so the cosine phase is never zero/negative-length.
    total_steps = max(num_train_steps, train_cfg["warmup_steps"] + 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=train_cfg["learning_rate"],
        warmup_steps=train_cfg["warmup_steps"],
        decay_steps=total_steps,
        end_value=0.0,
    )
    return optax.adamw(schedule, weight_decay=train_cfg["weight_decay"])


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        # The notebook may be running from another folder (for example after a session restart), so fall back
        # to the config that ships with the repository.
        shipped = Path(__file__).resolve().parents[2] / config_path
        if shipped.exists():
            path = shipped
    with open(path) as f:
        return yaml.safe_load(f)


def add_override_args(parser: argparse.ArgumentParser, training: bool = False) -> None:
    """Command-line overrides for values that otherwise come from the YAML config."""
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--vision", choices=sorted(VISION_ENCODERS), help="vision encoder")
    parser.add_argument("--language", choices=sorted(LANGUAGE_DECODERS), help="language decoder")
    if not training:
        return
    parser.add_argument("--dataset", help="Hugging Face dataset repo, e.g. clip-benchmark/wds_mscoco_captions")
    parser.add_argument("--split", help="dataset split to stream from")
    parser.add_argument("--image-field", help="image column (auto-detected if omitted)")
    parser.add_argument("--caption-field", help="caption column (auto-detected if omitted)")
    parser.add_argument("--num-examples", type=int, help="how many images to train on")
    parser.add_argument("--epochs", type=int, help="number of passes over those images")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--output-dir", help="checkpoint folder (default: checkpoints/{vision}_{language})")
    parser.add_argument("--log-every", type=int, help="print the loss every N steps")


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Applies command-line overrides on top of the YAML config, in place.

    If the vision/language pair changes and no --output-dir is given, the
    checkpoint folder follows the pair (checkpoints/{vision}_{language}) so
    different pairs never overwrite each other.
    """
    get = lambda name: getattr(args, name, None)  # noqa: E731 (generate has fewer flags)
    simple = {
        "vision": (cfg, "vision_encoder"),
        "language": (cfg, "language_decoder"),
        "dataset": (cfg["data"], "dataset_name"),
        "split": (cfg["data"], "split"),
        "image_field": (cfg["data"], "image_field"),
        "caption_field": (cfg["data"], "caption_field"),
        "num_examples": (cfg["data"], "num_examples"),
        "epochs": (cfg["train"], "num_epochs"),
        "batch_size": (cfg["train"], "batch_size"),
        "learning_rate": (cfg["train"], "learning_rate"),
        "warmup_steps": (cfg["train"], "warmup_steps"),
        "output_dir": (cfg["train"], "output_dir"),
        "log_every": (cfg["train"], "log_every"),
    }
    for flag, (section, key) in simple.items():
        if get(flag) is not None:
            section[key] = get(flag)
    if get("output_dir") is None and (get("vision") or get("language")):
        cfg["train"]["output_dir"] = f"checkpoints/{cfg['vision_encoder']}_{cfg['language_decoder']}"
    return cfg


def main(cfg: dict) -> TrainState:
    print("Loading models...", flush=True)
    dtype_frozen = resolve_dtype(cfg["dtype_frozen"])

    vlm = build_vlm(
        cfg["vision_encoder"],
        cfg["language_decoder"],
        cfg["projector"]["hidden_dim"],
        dtype_frozen,
        projector_dtype=resolve_dtype(cfg["projector"]["dtype"]),
    )
    num_patches = vlm.vision_encoder.num_patches
    seq_len = num_patches + cfg["max_text_len"]
    print(
        f"vision={cfg['vision_encoder']} language={cfg['language_decoder']} "
        f"num_patches={num_patches} seq_len={seq_len} devices={jax.local_device_count()}"
    )

    projector_params = init_projector_params(vlm, jax.random.PRNGKey(0))

    train_cfg = cfg["train"]
    steps_per_epoch = max(cfg["data"]["num_examples"] // train_cfg["batch_size"], 1)
    num_train_steps = steps_per_epoch * train_cfg["num_epochs"]
    # iter_batches also yields a final partial batch, so the real count rounds up
    total_steps = -(-cfg["data"]["num_examples"] // train_cfg["batch_size"]) * train_cfg["num_epochs"]
    print(f"total_steps={total_steps} epochs={train_cfg['num_epochs']}", flush=True)

    optimizer = build_optimizer(train_cfg, num_train_steps)
    state = TrainState.create(apply_fn=None, params=projector_params, tx=optimizer)
    frozen = frozen_params(vlm)

    data_parallel = train_cfg.get("data_parallel", False) and jax.local_device_count() > 1
    if train_cfg.get("data_parallel", False) and not data_parallel:
        print("data_parallel=true but only one device is visible; falling back to single-device training.")

    if data_parallel:
        num_devices = jax.local_device_count()
        assert train_cfg["batch_size"] % num_devices == 0, (
            f"train.batch_size ({train_cfg['batch_size']}) must be divisible by "
            f"the number of visible devices ({num_devices}) when data_parallel=true"
        )
        train_step = make_pmap_train_step(vlm, num_patches)
        state = replicate(state)
        # `frozen` is left un-replicated: `in_axes=None` in make_pmap_train_step
        # tells pmap to broadcast this single copy to every device itself,
        # rather than expecting a pre-replicated (num_devices, ...) pytree.
    else:
        train_step = make_train_step(vlm, num_patches)

    os.makedirs(train_cfg["output_dir"], exist_ok=True)
    print("Training...", flush=True)
    step = 0
    start = time.time()
    for epoch in range(train_cfg["num_epochs"]):
        for batch in iter_batches(
            cfg["data"],
            vlm.language_decoder.tokenizer,
            vlm.vision_encoder.image_processor,
            vlm.language_decoder.image_token_id,
            num_patches,
            cfg["prompt_template"],
            cfg["max_text_len"],
            train_cfg["batch_size"],
        ):
            batch = {k: jnp.asarray(v) for k, v in batch.items()}
            if data_parallel:
                batch = shard_batch_for_pmap(batch, jax.local_device_count())
            state, loss = train_step(state, frozen, batch)
            step += 1

            if step % train_cfg["log_every"] == 0 or step == 1 or step == total_steps:
                loss_val = float(loss[0]) if data_parallel else float(loss)
                print(f"epoch={epoch} step={step} loss={loss_val:.4f} elapsed={time.time() - start:.1f}s", flush=True)
            if step % train_cfg["save_every"] == 0:
                save_checkpoint(train_cfg["output_dir"], step, unreplicate(state) if data_parallel else state)

    final_state = unreplicate(state) if data_parallel else state
    save_checkpoint(train_cfg["output_dir"], step, final_state)
    print(f"checkpoint saved to {train_cfg['output_dir']}", flush=True)

    print(f"done. final step={step}", flush=True)
    return final_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_override_args(parser, training=True)
    args = parser.parse_args()
    main(apply_overrides(load_config(args.config), args))
