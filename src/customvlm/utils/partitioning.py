"""dtype + device helpers. Training defaults to a single device (`jax.jit`)
since a small connector-only training run does not need multi-core
parallelism to be practical; `data_parallel=true` in config switches to a
`pmap` path that replicates the frozen bf16 params + the projector across all
visible TPU cores and shards the batch across them.
"""

import jax
import jax.numpy as jnp

DTYPE_MAP = {
    "float32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "float16": jnp.float16,
}


def resolve_dtype(name: str) -> jnp.dtype:
    return DTYPE_MAP[name]


def device_count() -> int:
    return jax.local_device_count()


def shard_batch_for_pmap(batch: dict, num_devices: int) -> dict:
    """Splits the leading batch dim into (num_devices, per_device_batch, ...).
    Assumes the caller already sized batches so batch_size % num_devices == 0.
    """
    return {k: v.reshape((num_devices, -1) + v.shape[1:]) for k, v in batch.items()}


def replicate(tree):
    """Puts one copy of `tree` on every local device, for `jax.pmap`'s
    replicated (non-batch-sharded) arguments -- e.g. a `TrainState`.
    """
    return jax.device_put_replicated(tree, jax.local_devices())


def unreplicate(tree):
    """Inverse of `replicate`: takes device 0's copy (all devices hold an
    identical copy after an all-reduced update, so any one of them will do).
    """
    return jax.tree_util.tree_map(lambda x: x[0], tree)
