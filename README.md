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

The language model's input embeddings for the 196 image slots are overwritten with the projected patch embeddings (the `[CLS]` token is dropped where the encoder has one; SigLIP has none). The rest of the sequence is ordinary token embeddings. Position ids are sequential across the whole sequence and attention is causal, so text tokens attend to the image and the image slots never attend to text.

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
| Batch size | 8 (4 for TinyLlama, 2 for Gemma 2) |
| Epochs | 2 |
| Text length | 64 tokens after the image slots |

The frozen weights are passed into the jitted train step as ordinary arguments instead of being closed over. Closing over them made XLA try to constant-fold ops over about 100M frozen values, which added minutes to compilation. An optional `pmap` path shards the batch across all TPU cores (`train.data_parallel` in `configs/default.yaml`).

Two details turned out to matter. COCO's `txt` field holds all five captions in one string, and training on that joined string made the model write lists of captions and pushed EOS beyond the 64-token limit, so one caption per image is used. A learning rate of 1e-4 on 8,000 images was also too little signal: the projector produced captions that ignored the image.

## Results

Trained with the recipe above, most of the 20 pairs name the right subject on held-out photos, but they differ in detail and some get things wrong: for the photo of a dog in the table below, `beit` + `opt` writes "A man and a woman standing in a field". The comparison is three photos checked by hand. There is no quantitative evaluation yet (no CIDEr, BLEU or similar on a held-out set).

The weights of each pair (the projector and its AdamW state, a few tens of MB; no frozen weights) are on Hugging Face at `NSTiwari/<vision>-<language>-tpu`.

### Caption comparison

Three held-out photos captioned by every pair of vision encoder and language model, with the default decoding (greedy, no-repeat 3-gram, 32 tokens). These are qualitative examples, not a benchmark score. Each cell is one caption: the image is the column group, the vision encoder is the row, and the language model is named in the last row.

<table>
<tr><th>Vision</th>
<th colspan="4"><img src="docs/benchmark/image_1.jpg" width="150"><br>image_1</th>
<th colspan="4"><img src="docs/benchmark/image_2.jpg" width="150"><br>image_2</th>
<th colspan="4"><img src="docs/benchmark/image_3.jpg" width="150"><br>image_3</th>
</tr>
<tr><td><b>SigLIP</b></td><td><sub>A plate of food is on a plate.</sub></td><td><sub>A dessert with a spoon and a fork.</sub></td><td><sub>A plate of food with a fork and knife on it.</sub></td><td><sub>A plate of food with a spoon and fork.</sub></td><td><sub>A black motorcycle parked in a field.</sub></td><td><sub>A black motorcycle parked in a field.</sub></td><td><sub>A motorcycle parked in a grassy field.</sub></td><td><sub>A black motorcycle sitting in a field of grass.</sub></td><td><sub>A dog with a pink collar and a pink bow.</sub></td><td><sub>A dog is smiling at a dog.</sub></td><td><sub>A dog with a brown and black fur coat is smiling.</sub></td><td><sub>A dog with a pink collar and a pink leash.</sub></td></tr>
<tr><td><b>SigLIP 2</b></td><td><sub>A plate of food on a table with a spoon.</sub></td><td><sub>A plate of food on a table with a spoon.</sub></td><td><sub>A plate of food with a fork and spoon on it.</sub></td><td><sub>A plate of food with a fork and spoon.</sub></td><td><sub>A motorcycle parked in a grassy area.</sub></td><td><sub>A black motorcycle parked in a field.</sub></td><td><sub>A motorcycle parked in a grassy area.</sub></td><td><sub>A black motorcycle parked on a green lawn.</sub></td><td><sub>A dog with a pink collar and a pink bow.</sub></td><td><sub>A dog with a yellow collar is looking at a camera.</sub></td><td><sub>A dog with a pink collar and a black and white collar.</sub></td><td><sub>A dog with a collar and a pink leash.</sub></td></tr>
<tr><td><b>ViT</b></td><td><sub>A plate of food and a plate of dessert.</sub></td><td><sub>A plate of food on a plate with a plate of white wine.</sub></td><td><sub>A plate of food with a fork and knife on it.</sub></td><td><sub>A plate of food with a fork and knife on it.</sub></td><td><sub>A black and white motorcycle with a red and white license plate.</sub></td><td><sub>A motorcycle is parked on a street.</sub></td><td><sub>A motorcycle parked on a street with a red and black color scheme.</sub></td><td><sub>A motorcycle parked in a garage with a motorcycle helmet on the floor.</sub></td><td><sub>A dog is sitting on a dog&#x27;s shoulder.</sub></td><td><sub>A dog is sitting on a table with a small dog.</sub></td><td><sub>A dog with a black and white collar on its head.</sub></td><td><sub>A dog is sitting in front of a car.</sub></td></tr>
<tr><td><b>CLIP</b></td><td><sub>A plate of food is sitting on a table.</sub></td><td><sub>A plate of food with a fork and knife on it.</sub></td><td><sub>A plate of food with a fork and spoon on it.</sub></td><td><sub>A plate of food with a fork and a knife.</sub></td><td><sub>A motorcycle is parked in a field.</sub></td><td><sub>A motorcycle parked on a grassy field.</sub></td><td><sub>A motorcycle parked in the grass near a house.</sub></td><td><sub>A motorcycle parked in a field of grass.</sub></td><td><sub>A dog is sitting on a table.</sub></td><td><sub>A dog that is wearing a dog collar.</sub></td><td><sub>A dog wearing a red shirt and a black bow tie.</sub></td><td><sub>A dog with a red collar and a red bandana around its neck.</sub></td></tr>
<tr><td><b>BEiT</b></td><td><sub>A plate of food is sitting on a table.</sub></td><td><sub>A dog is sitting on a chair with a bowl of food.</sub></td><td><sub>A plate of food with a knife and fork on it.</sub></td><td><sub>A plate of food with a fork and knife.</sub></td><td><sub>A motorcycle parked in a field.</sub></td><td><sub>A motorcycle is parked on a street.</sub></td><td><sub>A motorcycle parked on the side of the road.</sub></td><td><sub>A motorcycle is parked on the side of the road.</sub></td><td><sub>A dog is sitting on a chair in a room.</sub></td><td><sub>A man and a woman standing in a field.</sub></td><td><sub>A brown and white dog is sitting on a bed.</sub></td><td><sub>A dog is sitting on a bench with a leash.</sub></td></tr>
<tr><td><b>Language</b></td><td><b><sub>GPT-2</sub></b></td><td><b><sub>OPT</sub></b></td><td><b><sub>TinyLlama</sub></b></td><td><b><sub>Gemma 2</sub></b></td><td><b><sub>GPT-2</sub></b></td><td><b><sub>OPT</sub></b></td><td><b><sub>TinyLlama</sub></b></td><td><b><sub>Gemma 2</sub></b></td><td><b><sub>GPT-2</sub></b></td><td><b><sub>OPT</sub></b></td><td><b><sub>TinyLlama</sub></b></td><td><b><sub>Gemma 2</sub></b></td></tr>
</table>

## Supported models

| Vision encoder | Checkpoint |
|---|---|
| `clip` | `openai/clip-vit-base-patch16` (vision tower) |
| `vit` | `google/vit-base-patch16-224-in21k` |
| `beit` | `microsoft/beit-base-patch16-224-pt22k` |
| `siglip` | `google/siglip-base-patch16-224` (vision tower) |
| `siglip2` | `google/siglip2-base-patch16-224` (vision tower) |

| Language model | Checkpoint |
|---|---|
| `gpt2` | `gpt2` |
| `opt` | `facebook/opt-125m` |
| `llama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `gemma2` | `google/gemma-2-2b` (gated) |

Any vision model can be paired with any language model. `dinov2` is registered but does not work yet (its patch count does not match the image size).

`transformers` 4.46 has no Flax class for SigLIP, SigLIP 2 or Gemma 2, and its Flax loader cannot read sharded safetensors checkpoints (which is how Gemma ships). These three are therefore implemented in this repository as Flax modules that read the safetensors files directly (see Implementation notes).

### Tested pairs

All 20 combinations of the five vision encoders and four language models have been trained with the recipe above and tested by captioning held-out photos. Each projector is on Hugging Face at `NSTiwari/<vision>-<language>-tpu`, for example [`NSTiwari/clip-gpt2-tpu`](https://huggingface.co/NSTiwari/clip-gpt2-tpu). The caption table under Results shows what each pair produces.

## Reproduce

Two Colab notebooks, each meant for a TPU runtime and run top to bottom:

| Notebook | | |
|---|---|---|
| `notebooks/train.ipynb` | Train a pair; optionally upload the projector to `<user>/<vision>-<language>-tpu` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/train.ipynb) |
| `notebooks/inference.ipynb` | Caption your own images first with an untrained (random) projector, then with the projector downloaded from Hugging Face, to see what training adds | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/inference.ipynb) |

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

Gemma 2 and uploads need a Hugging Face token. In Colab, add it as a secret named `HF_TOKEN` (key icon in the sidebar, with Notebook access on). A Write-role token is needed to upload, a Read token is enough for gated downloads, and Gemma 2 also requires accepting its license on its model page.

## Implementation notes

- `transformers` is pinned to 4.46.0, the last release with the Flax model classes (version 5 dropped Flax). JAX removed `jax.core.get_opaque_trace_state` in 0.11.0, so Flax must be at least 0.12.9.
- The Flax language models do not accept `inputs_embeds`, which the projector needs. `src/customvlm/language/embeds_patch.py` adds it with a thin subclass per architecture, reusing the original module setup so the pretrained parameters load unchanged.
- Pretrained PyTorch weights are converted to Flax at load time (`from_pt=True`); CPU torch is used only for that.
- `src/customvlm/language/gemma2_flax.py` is a Flax port of Gemma 2 (ported from `modeling_gemma2.py` in 4.46.0): four RMSNorms per layer with `(1 + weight)` scaling, attention-score soft-capping before the mask, final-logit soft-capping, a sliding window on even layers, grouped-query attention, tied embeddings scaled by the square root of the hidden size, and an `inputs_embeds` path. Weights are read from the safetensors shards and validated against the expected parameter shapes. Following PaliGemma, BOS is placed right after the image slots.
- `src/customvlm/vision/siglip_flax.py` is a Flax SigLIP vision tower (pre-norm ViT, convolutional patch embedding, learned positions, no CLS token, tanh-approximate GELU). SigLIP and SigLIP 2 base-224 share this layout, so one module serves both; the attention-pooling head is not loaded, and all patch tokens are passed to the projector.
- Both ports were checked against the PyTorch implementations, first on small random models (maximum difference around 1e-6, including the sliding-window path) and then on the real checkpoints on a TPU with `python -m customvlm.utils.check_ports siglip|siglip2|gemma2`. SigLIP and SigLIP 2 agree to a relative error of about 3e-4 in float32 (compared at full matmul precision, because a TPU otherwise runs float32 matmuls at bfloat16-like precision). Gemma 2 in bfloat16 differs by about 1.2% in the logits and picks the same next token on 96 to 100% of positions.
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
