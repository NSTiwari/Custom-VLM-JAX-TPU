"""Name -> HF checkpoint registries for the pluggable vision/language pair.

Vision encoders and language decoders are looked up by these short names from
config; swapping the pair used by the VLM is a one-line config change, since
every loader in vision/encoders.py and language/decoders.py returns dims read
from the underlying HF config rather than hardcoding them.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class VisionSpec:
    checkpoint: str
    architecture: str  # "clip", "vit", "dinov2", "beit"


@dataclass(frozen=True)
class LanguageSpec:
    checkpoint: str
    architecture: str  # "gemma", "llama", "gpt2", "opt"
    gated: bool = False  # requires an accepted HF license + HF_TOKEN


VISION_ENCODERS = {
    "clip": VisionSpec("openai/clip-vit-base-patch16", "clip"),
    "vit": VisionSpec("google/vit-base-patch16-224-in21k", "vit"),
    "dinov2": VisionSpec("facebook/dinov2-base", "dinov2"),
    "beit": VisionSpec("microsoft/beit-base-patch16-224-pt22k", "beit"),
}

LANGUAGE_DECODERS = {
    "gemma": LanguageSpec("google/gemma-2b", "gemma", gated=True),
    # TinyLlama is a plain Llama-architecture checkpoint (model_type == "llama")
    # that is fully ungated, so FlaxLlamaForCausalLM loads it with no HF token.
    "llama": LanguageSpec("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama"),
    "gpt2": LanguageSpec("gpt2", "gpt2"),
    "opt": LanguageSpec("facebook/opt-125m", "opt"),
}
