"""The one trainable component: a token-wise MLP that projects vision-encoder
patch embeddings into the language decoder's embedding space (LLaVA-style
connector: Linear -> GELU -> Linear, applied independently at every patch
position via `nn.Dense`'s implicit broadcast over leading dims).
"""

import flax.linen as nn
import jax.numpy as jnp


class MLPProjector(nn.Module):
    output_dim: int
    hidden_dim: int = 1024
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """x: (B, num_patches, vision_hidden_size) -> (B, num_patches, output_dim)."""
        x = nn.Dense(self.hidden_dim, dtype=self.dtype)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.output_dim, dtype=self.dtype)(x)
        return x
