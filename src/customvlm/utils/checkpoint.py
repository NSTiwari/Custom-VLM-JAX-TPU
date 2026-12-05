"""Checkpointing for the projector's TrainState -- the only trainable state in
this project (the vision encoder and language decoder are frozen pretrained
weights re-downloaded from the Hub, not checkpointed here).

Uses `flax.serialization`'s plain msgpack byte format written directly to a
file, rather than `orbax-checkpoint`'s async/sharded machinery (which `flax`
pulls in as a dependency and which `flax.training.checkpoints` normally
delegates to): orbax's default tensorstore/ocdbt backend mis-builds `file://`
URLs from Windows backslash paths and fails outright there, and this
project's checkpoint payload (a small MLP's params + Adam state) is far too
small to need orbax's sharded/async design anyway.
"""

import os

from flax import serialization


def _path_for(output_dir: str, step: int) -> str:
    return os.path.join(output_dir, f"checkpoint_{step}.msgpack")


def save(output_dir: str, step: int, train_state) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(_path_for(output_dir, step), "wb") as f:
        f.write(serialization.to_bytes(train_state))


def restore(output_dir: str, target, step: int | None = None):
    if step is None:
        step = latest_step(output_dir)
        if step is None:
            raise FileNotFoundError(f"No checkpoints found in {output_dir}")
    with open(_path_for(output_dir, step), "rb") as f:
        return serialization.from_bytes(target, f.read())


def latest_step(output_dir: str) -> int | None:
    if not os.path.isdir(output_dir):
        return None
    steps = []
    prefix, suffix = "checkpoint_", ".msgpack"
    for name in os.listdir(output_dir):
        if name.startswith(prefix) and name.endswith(suffix):
            steps.append(int(name[len(prefix) : -len(suffix)]))
    return max(steps) if steps else None
