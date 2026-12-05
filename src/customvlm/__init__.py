"""Build your own VLM: connect a vision encoder to a language model on TPU.

The public names are imported lazily so that `import customvlm` stays cheap and doesn't
pull in JAX (and open the TPU) until a model is actually used.
"""

__all__ = ["VLM", "build_vlm", "compute_logits", "compute_loss", "init_projector_params"]


def __getattr__(name):
    if name in __all__:
        from customvlm import model

        return getattr(model, name)
    raise AttributeError(f"module 'customvlm' has no attribute {name!r}")
