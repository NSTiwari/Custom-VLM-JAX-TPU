# Build Your Own VLM on TPU

The vision encoder and language model stay frozen; you train the projector between them.

Connect a pretrained vision encoder to a pretrained language model and train the projector between them on a Google Colab TPU, in Flax/JAX.

A frozen vision encoder and a frozen language model are joined by a small trainable projector (the LLaVA recipe). Only the projector is trained, on COCO captions (about 30,000 images).

```
image -> vision encoder -> projector -> language model -> caption
          (frozen)        (trained)       (frozen)
```

![The web app: drag a vision encoder and a language model into place, then download a ready-to-run notebook](docs/screenshot.png)

## Run it

Two notebooks, one for each step. Open one in Colab, choose a TPU runtime and run the cells in order.

| Notebook | What it does | |
|---|---|---|
| `notebooks/train.ipynb` | Trains the projector for a vision + language pair and can upload the weights to Hugging Face | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/train.ipynb) |
| `notebooks/inference.ipynb` | Loads the weights from Hugging Face and captions your own images | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NSTiwari/Custom-VLM-JAX-TPU/blob/main/notebooks/inference.ipynb) |

**Train:** a form sets the dataset, number of images, the two models, epochs, batch size, learning rate and (optionally) your Hugging Face username for the upload. Tick `UPLOAD_TO_HF` to save the weights. A preview cell shows a few random image and caption pairs from the dataset before you train.

**Inference:** set the pair and your Hugging Face username, then caption an image by file name (`IMAGE_NAME`, for an image you uploaded in Colab's Files panel), or leave it empty to pick a file. The model loads once and is not reloaded between images.

Colab deletes its files when the runtime resets, so upload the weights after training. Each trained pair goes to its own Hugging Face repo, named `<username>/<vision>-<language>-tpu` (for example `your-username/clip-gpt2-tpu`), and holds only the weights. The loaded model holds the TPU, so restart the session before training again.

## Web app

The page in `web/` builds either notebook with your settings filled in. Pick a vision encoder and a language model, set the options, and download the notebook; then upload it in Colab (File → Upload notebook). The Train tab shows a few random image and caption pairs from the chosen dataset (Shuffle for another set), and the Inference tab checks which pairs already have weights on Hugging Face. Everything runs in the browser, and nothing is sent anywhere.

To host it, deploy the repo on Vercel as a static site with the root directory set to `web`. To try it locally, run `python -m http.server` in the repo folder and open `http://localhost:8000/web/`.

## Supported models

| Vision encoder | Language model |
|---|---|
| `clip`, `vit`, `beit` | `gpt2`, `opt`, `llama` (TinyLlama), `gemma` |

Any vision model can be paired with any language model. `dinov2` is registered but doesn't work yet (its patch count doesn't match the image size). `vit` + `gpt2` and `vit` + `llama` have been trained and used for captioning end to end. The other pairs share the same code but haven't been run yet.

## Command line

The notebook calls these. Every flag is optional and falls back to `configs/default.yaml`.

```bash
pip install -e ".[tpu]"
python -m customvlm.train --vision clip --language gpt2 \
    --dataset clip-benchmark/wds_mscoco_captions --split train \
    --num-examples 30000 --epochs 2 --batch-size 8 --learning-rate 5e-4
python -m customvlm.generate --vision clip --language gpt2 --image your_image.jpg
```

Image and caption columns are detected automatically, or set them with `--image-field` and `--caption-field`. If training runs out of memory, lower `--batch-size`.

To caption many images from Python without reloading:

```python
from customvlm.generate import load_captioner

captioner = load_captioner("clip", "gpt2")   # loads once
captioner("a.jpg")
captioner("b.jpg")
```

## Hugging Face token (Gemma and uploads)

You only need a token to download Gemma or other gated models, to upload your weights, or to load weights from a private repo. In Colab:

1. Create a token at https://huggingface.co/settings/tokens. To upload, give it write access (the *Write* role). A *Read* token is enough for gated downloads.
2. Click the key icon (Secrets) in the left sidebar, press **Add new secret**, name it `HF_TOKEN` and paste the token.
3. Switch on **Notebook access**, then run the token cell in the notebook.

Gemma also needs you to accept its license on its Hugging Face page.

## Notes

- `transformers` is pinned to 4.46.0. Version 5 removed Flax support, and 4.46.0 is the last release with the Flax model classes.
- The Flax language models don't accept `inputs_embeds`, which the projector needs. `src/customvlm/language/embeds_patch.py` adds it with a thin subclass per model.
- SigLIP isn't supported because `transformers` has never had a Flax version of it.
- Checkpoints use `flax.serialization` (plain msgpack) rather than Orbax, which fails on Windows paths.

## Layout

```
src/customvlm/   registry, model wiring, training, generation
configs/         default.yaml
notebooks/       train.ipynb, inference.ipynb
web/             the notebook builder page
```
