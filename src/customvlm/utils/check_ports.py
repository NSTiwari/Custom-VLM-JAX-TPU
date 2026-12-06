"""Checks the two models written in this repository against the PyTorch originals in transformers.

SigLIP / SigLIP 2 and Gemma 2 have no Flax class in transformers, so `vision/siglip_flax.py` and
`language/gemma2_flax.py` are ports. Run this once on a TPU runtime (it needs PyTorch, which Colab has) before
training with them:

    python -m customvlm.utils.check_ports siglip
    python -m customvlm.utils.check_ports siglip2
    python -m customvlm.utils.check_ports gemma2

Each check feeds the same input to the PyTorch model and the Flax port and reports how far apart the outputs are.
"""

import argparse
import copy

import jax
import jax.numpy as jnp
import numpy as np

from customvlm.registry import LANGUAGE_DECODERS, VISION_ENCODERS


def _report(name: str, flax_out: np.ndarray, torch_out: np.ndarray, tolerance: float) -> bool:
    flax_out, torch_out = np.asarray(flax_out, np.float32), np.asarray(torch_out, np.float32)
    relative = float(np.linalg.norm(flax_out - torch_out) / (np.linalg.norm(torch_out) + 1e-12))
    ok = relative < tolerance
    print(f"  {name}: relative error {relative:.2e}, max abs diff {np.abs(flax_out - torch_out).max():.2e} -> {'OK' if ok else 'MISMATCH'}")
    return ok


def check_siglip(which: str) -> bool:
    import torch
    from transformers import SiglipVisionModel

    from customvlm.vision.siglip_flax import load_siglip

    checkpoint = VISION_ENCODERS[which].checkpoint
    print(f"Checking {checkpoint} (float32)")
    reference = SiglipVisionModel.from_pretrained(checkpoint, torch_dtype=torch.float32, attn_implementation="eager").eval()
    module, params, _ = load_siglip(checkpoint, jnp.float32)

    pixels = np.random.default_rng(0).normal(size=(2, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        expected = reference(pixel_values=torch.from_numpy(pixels)).last_hidden_state.numpy()
    inputs = jnp.asarray(pixels.transpose(0, 2, 3, 1))
    # A TPU runs float32 matmuls at reduced (bfloat16-like) precision by default, which alone gives a ~2% difference
    # over 12 layers. Compare at full precision so that only a real bug can show up as a mismatch.
    with jax.default_matmul_precision("highest"):
        actual = module.apply({"params": params}, inputs).last_hidden_state
    return _report("patch embeddings (full precision)", actual, expected, tolerance=2e-3)


def check_gemma2() -> bool:
    import torch
    from transformers import AutoTokenizer, Gemma2ForCausalLM

    from customvlm.language.gemma2_flax import Gemma2ForCausalLM as FlaxGemma2
    from customvlm.language.gemma2_flax import load_gemma2

    checkpoint = LANGUAGE_DECODERS["gemma2"].checkpoint
    print(f"Checking {checkpoint} (bfloat16)")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    text = "The capital of France is Paris, and the largest city in Germany is Berlin. A photo of a dog on a street shows"
    ids = tokenizer(text, return_tensors="np")["input_ids"].astype(np.int32)  # includes <bos>
    print(f"  {ids.shape[1]} tokens")

    reference = Gemma2ForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, attn_implementation="eager").eval()
    config, params = load_gemma2(checkpoint, jnp.bfloat16)

    ok = True
    # window=None keeps the checkpoint's own sliding window (4096, longer than this text); window=8 is shorter
    # than the text, so it exercises the sliding-window layers.
    for window in (None, 8):
        label = "default attention window" if window is None else f"sliding window {window}"
        flax_config = copy.copy(config)
        for layer in reference.model.layers:
            layer.sliding_window = window or config.sliding_window
        if window:
            flax_config.sliding_window = window
        module = FlaxGemma2(config=flax_config, dtype=jnp.bfloat16)

        with torch.no_grad():
            expected = reference(input_ids=torch.from_numpy(ids).long(), use_cache=False).logits.float().numpy()
        from_ids = module.apply({"params": params}, input_ids=jnp.asarray(ids)).logits
        embeds = module.apply({"params": params}, jnp.asarray(ids), method=module.embed_text)
        from_embeds = module.apply({"params": params}, inputs_embeds=embeds).logits

        print(f"  {label}")
        ok &= _report("logits", from_ids, expected, tolerance=0.05)
        agree = float(np.mean(np.argmax(np.asarray(from_ids, np.float32), -1) == np.argmax(expected, -1)))
        print(f"  next-token agreement with PyTorch: {agree:.0%} -> {'OK' if agree >= 0.9 else 'MISMATCH'}")
        ok &= agree >= 0.9
        ok &= _report("inputs_embeds path vs input_ids path", from_embeds, from_ids, tolerance=1e-3)
    return bool(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["siglip", "siglip2", "gemma2"])
    args = parser.parse_args()
    print("devices:", jax.devices())
    ok = check_gemma2() if args.model == "gemma2" else check_siglip(args.model)
    print("\nRESULT:", "the port matches PyTorch." if ok else "the port does NOT match PyTorch; do not train with it yet.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
