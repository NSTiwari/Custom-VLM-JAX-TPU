# Build Your Own VLM on TPU

The vision encoder and language model stay frozen; you train the projector between them.

A LLaVA stage-1 style vision-language model in Flax/JAX. A pretrained vision encoder and a pretrained causal language model are kept frozen in bfloat16, and a small MLP projector that maps image patch embeddings into the language model's embedding space is the only trained component. Training and inference run on a single Colab TPU.

```
image (224x224)
  -> vision encoder         frozen, bf16      196 patch embeddings, dim d_v
  -> MLP projector          trained, fp32     Linear(d_v, 1024) -> GELU -> Linear(1024, d_lm)
  -> language model         frozen, bf16      causal LM over [image tokens | prompt | caption]
  -> caption
```

## Method

**Sequence layout.** Each example is one fixed-length sequence:

```
[ image slot x 196 ][ "Caption: " ][ caption tokens ][ EOS ][ padding ]
```

The language model's input embeddings for the 196 image slots are overwritten with the projected patch embeddings (the `[CLS]` token is dropped). The rest of the sequence is ordinary token embeddings. Position ids are sequential across the whole sequence and attention is causal, so text tokens attend to the image and the image slots never attend to text.

**Loss.** Token-level cross-entropy with the usual next-token shift, computed only over the caption and EOS positions. Image slots, the prompt and padding are masked out. Gradients flow back through both frozen networks to reach the projector, so memory is dominated by activations of the frozen models rather than by trainable parameters.

**What is trained.** For ViT-B/16 with TinyLlama (d_v = 768, d_lm = 2048) that is about 2.9M parameters, against roughly 1.2B frozen. With GPT-2 (d_lm = 768) it is about 1.6M. The projector dimensions are read from the two models' own configs, so any vision and language model can be paired without code changes.

**Decoding.** Greedy by default, with a no-repeat 3-gram constraint and a 32-token limit. There is no KV cache: each step re-runs the forward pass over the fixed-length padded sequence, so there is a single jit compilation for the whole loop.

## Training recipe

| | |
|---|---|
| Data | `clip-benchmark/wds_mscoco_captions`, 30,000 images, streamed |
| Captions | one caption per image, sampled at random on each pass (COCO provides five) |
| Frozen weights | bfloat16 |
| Projector | float32, hidden size 1024 |
| Optimizer | AdamW, weight decay 0.01 |
| Schedule | linear warmup (200 steps) then cosine decay to 0 |
| Learning rate | 5e-4 |
| Batch size | 8 (4 for TinyLlama, 2 to 4 for Gemma) |
| Epochs | 2 |
| Text length | 64 tokens after the image slots |

The frozen weights are passed into the jitted train step as ordinary arguments instead of being closed over. Closing over them made XLA try to constant-fold ops over about 100M frozen values, which added minutes to compilation. An optional `pmap` path shards the batch across all TPU cores (`train.data_parallel` in `configs/default.yaml`).

Two details turned out to matter. COCO's `txt` field holds all five captions in one string, and training on that joined string made the model write lists of captions and pushed EOS beyond the 64-token limit, so one caption per image is used. A learning rate of 1e-4 on 8,000 images was also too little signal: the projector produced captions that ignored the image.

## Results

Trained with the recipe above, ViT-B/16 + TinyLlama captions held-out photos with captions grounded in the image, for example "A man standing in front of podium" for a conference talk and "A dog with a leash on its neck" for a close-up of a dog. These come from a handful of images checked by hand. There is no quantitative evaluation yet (no CIDEr, BLEU or similar on a held-out set).

Weights for this pair: [`NSTiwari/vit-llama-tpu`](https://huggingface.co/NSTiwari/vit-llama-tpu) (the projector and its AdamW state, about 35 MB; no frozen weights).

## Supported models

| Vision encoder | Checkpoint |
|---|---|
| `clip` | `openai/clip-vit-base-patch16` (vision tower) |
| `vit` | `google/vit-base-patch16-224-in21k` |
| `beit` | `microsoft/beit-base-patch16-224-pt22k` |

| Language model | Checkpoint |
|---|---|
| `gpt2` | `gpt2` |
| `opt` | `facebook/opt-125m` |
| `llama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `gemma` | `google/gemma-2b` (gated) |

Any vision model can be paired with any language model; the table below tracks which pairs have actually been run. `dinov2` is registered but does not work yet (its patch count does not match the image size), and SigLIP is not supported because `transformers` never had a Flax version of it.

### Tested pairs

A pair counts as tested when it trains with the recipe above and its captions name the right subject on a few held-out photos. The weights column links to the trained projector on Hugging Face where it has been uploaded. The table is updated as each pair is run.

| Vision | Language | Status | Weights | Notes |
|---|---|---|---|---|
| `vit` | `gpt2` | tested | not uploaded yet | |
| `vit` | `llama` | tested | [`vit-llama-tpu`](https://huggingface.co/NSTiwari/vit-llama-tpu) | most detailed captions so far |
| `vit` | `opt` | untested | | |
| `vit` | `gemma` | untested | | gated model |
| `clip` | `gpt2` | tested | [`clip-gpt2-tpu`](https://huggingface.co/NSTiwari/clip-gpt2-tpu) | less detailed than `vit` + `llama` |
| `clip` | `llama` | untested | | |
| `clip` | `opt` | untested | | |
| `clip` | `gemma` | untested | | gated model |
| `beit` | `gpt2` | untested | | |
| `beit` | `llama` | untested | | |
| `beit` | `opt` | untested | | |
| `beit` | `gemma` | untested | | gated model |

## Reproduce

Two Colab notebooks, each meant for a TPU runtime and run top to bottom:

| Notebook | | |
|---|---|---|
| `notebooks/train.ipynb` | Train a pair; optionally upload the projector to `<user>/<vision>-<language>-tpu` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/train.ipynb) |
| `notebooks/inference.ipynb` | Download the projector from Hugging Face and caption your own images | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/inference.ipynb) |

Or from the command line (every flag falls back to `configs/default.yaml`):

```bash
pip install -e ".[tpu]"
python -m customvlm.train --vision vit --language llama \
    --dataset clip-benchmark/wds_mscoco_captions --split train \
    --num-examples 30000 --epochs 2 --batch-size 4 --learning-rate 5e-4
python -m customvlm.generate --vision vit --language llama --image your_image.jpg
```

Image and caption columns are detected automatically, or set with `--image-field` and `--caption-field`. If training runs out of memory, lower `--batch-size`. To caption many images without reloading the models:

```python
from customvlm.generate import load_captioner

captioner = load_captioner("vit", "llama")   # loads once
captioner("a.jpg")
captioner("b.jpg")
```

Colab deletes its files when the runtime resets, so upload the weights after training. The loaded model holds the TPU, so restart the session before training again.

Gemma and uploads need a Hugging Face token. In Colab, add it as a secret named `HF_TOKEN` (key icon in the sidebar, with Notebook access on). A Write-role token is needed to upload, a Read token is enough for gated downloads, and Gemma also requires accepting its license on its model page.

## Implementation notes

- `transformers` is pinned to 4.46.0, the last release with the Flax model classes (version 5 dropped Flax). JAX removed `jax.core.get_opaque_trace_state` in 0.11.0, so Flax must be at least 0.12.9.
- The Flax language models do not accept `inputs_embeds`, which the projector needs. `src/customvlm/language/embeds_patch.py` adds it with a thin subclass per architecture, reusing the original module setup so the pretrained parameters load unchanged. Gemma's embedding scale (the square root of the hidden size) is applied to token embeddings before merging.
- Pretrained PyTorch weights are converted to Flax at load time (`from_pt=True`); CPU torch is used only for that.
- Checkpoints are written with `flax.serialization` (plain msgpack) rather than Orbax, which fails on Windows paths.

## Layout

```
src/customvlm/   registry, model wiring, data, training, generation
configs/         default.yaml
notebooks/       train.ipynb, inference.ipynb
web/             static page that builds a configured notebook
docs/            screenshot
```

## Notebook builder

`web/` is a static page (no backend) that fills in either notebook's configuration form: drag a vision encoder and a language model into place, set the options and download the notebook, then upload it in Colab. It previews a few image and caption pairs from the chosen dataset and checks which pairs already have weights on Hugging Face. To host it, deploy the repo on Vercel with the root directory set to `web`; to try it locally, run `python -m http.server` in the repo folder and open `http://localhost:8000/web/`.

![The notebook builder: drag a vision encoder and a language model into place](docs/screenshot.png)
