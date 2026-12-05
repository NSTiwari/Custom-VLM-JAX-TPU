"""Streams a small image-caption subset from the Hub and yields fixed-shape
training batches: pixel_values, input_ids, labels, attention_mask, position_ids.

Uses `datasets` streaming mode with `.take(N)` so only the requested number of
examples are ever downloaded, not the full dataset.
"""

import random
from typing import Iterator

import datasets
import numpy as np

from customvlm.data.prompts import build_example


CAPTION_KEYS = ("caption", "captions", "text", "txt", "sentence", "sentences", "description")


def find_fields(example: dict, image_field=None, caption_field=None) -> tuple[str, str]:
    """Picks the image and caption columns of a dataset example.

    Explicit names win; otherwise the image is the first column holding a PIL
    image and the caption is the first column with a common caption name.
    """
    keys = list(example)
    if image_field is None:
        image_field = next((k for k in keys if hasattr(example[k], "convert")), None)
    if caption_field is None:
        caption_field = next((k for k in CAPTION_KEYS if k in example), None)
    for name, kind in ((image_field, "image"), (caption_field, "caption")):
        if name is None or name not in example:
            raise KeyError(
                f"Could not find the {kind} column (looked for {name!r}). "
                f"This dataset's columns are {keys}; set it explicitly with --{kind}-field."
            )
    return image_field, caption_field


def all_captions(value) -> list[str]:
    """Every caption an example holds. Some datasets (the COCO mirror) put several captions in one
    string, one per line, and others use a list. Training on them joined together teaches the model
    to write a list and pushes the end-of-caption token past the 64-token limit, so they are kept apart."""
    if isinstance(value, (list, tuple)):
        return [c for item in value for c in all_captions(item)]
    if isinstance(value, dict):
        value = value.get("raw") or value.get("text") or next(iter(value.values()))
    return [line.strip() for line in str(value).splitlines() if line.strip()]


def first_caption(value) -> str:
    """The first caption of an example, for previews."""
    return (all_captions(value) or [""])[0]


def load_examples(data_cfg: dict) -> datasets.IterableDataset:
    ds = datasets.load_dataset(
        data_cfg["dataset_name"],
        data_cfg.get("dataset_config"),
        split=data_cfg["split"],
        streaming=data_cfg.get("streaming", True),
    )
    ds = ds.shuffle(seed=data_cfg.get("seed", 0), buffer_size=data_cfg.get("shuffle_buffer_size", 1000))
    return ds.take(data_cfg["num_examples"])


def preview_examples(dataset_name, split="train", image_field=None, caption_field=None, count=6, seed=0, dataset_config=None):
    """A few (image, caption) pairs from the dataset, to check it before training.

    Streams only `count` examples, picks the columns the same way training does, and returns
    (pairs, image_field, caption_field), where each pair is (RGB PIL image, caption text).
    """
    cfg = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "split": split,
        "num_examples": count,
        "shuffle_buffer_size": 100,  # small, so the preview comes back quickly
        "seed": seed,
    }
    pairs = []
    for example in load_examples(cfg):
        if not pairs:
            image_field, caption_field = find_fields(example, image_field, caption_field)
        image = example[image_field]
        pairs.append((image.convert("RGB") if image.mode != "RGB" else image, first_caption(example[caption_field])))
    return pairs, image_field, caption_field


def iter_batches(
    data_cfg: dict,
    tokenizer,
    image_processor,
    image_token_id: int,
    num_patches: int,
    prompt_template: str,
    max_text_len: int,
    batch_size: int,
) -> Iterator[dict]:
    image_field = data_cfg.get("image_field")
    caption_field = data_cfg.get("caption_field")
    fields_resolved = False

    pixel_values_buf, input_ids_buf, labels_buf, attn_mask_buf = [], [], [], []

    def flush():
        seq_len = num_patches + max_text_len
        batch = {
            "pixel_values": np.concatenate(pixel_values_buf, axis=0),
            "input_ids": np.array(input_ids_buf, dtype=np.int32),
            "labels": np.array(labels_buf, dtype=np.int32),
            "attention_mask": np.array(attn_mask_buf, dtype=np.int32),
            "position_ids": np.broadcast_to(np.arange(seq_len, dtype=np.int32), (len(input_ids_buf), seq_len)),
        }
        pixel_values_buf.clear()
        input_ids_buf.clear()
        labels_buf.clear()
        attn_mask_buf.clear()
        return batch

    for example in load_examples(data_cfg):
        if not fields_resolved:
            image_field, caption_field = find_fields(example, image_field, caption_field)
            print(f"[data] using image column '{image_field}' and caption column '{caption_field}'", flush=True)
            fields_resolved = True
        image = example[image_field]
        if image.mode != "RGB":
            image = image.convert("RGB")
        # One caption per image, chosen at random each pass, so over several epochs the model sees all of them.
        caption = random.choice(all_captions(example[caption_field]) or [""])

        pixel_values = image_processor(images=image, return_tensors="np")["pixel_values"]
        input_ids, labels, attention_mask = build_example(
            tokenizer, image_token_id, num_patches, prompt_template, caption, max_text_len
        )

        pixel_values_buf.append(pixel_values)
        input_ids_buf.append(input_ids)
        labels_buf.append(labels)
        attn_mask_buf.append(attention_mask)

        if len(input_ids_buf) == batch_size:
            yield flush()

    if input_ids_buf:
        yield flush()
