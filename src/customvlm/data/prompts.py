"""Builds one fixed-length (input_ids, labels, attention_mask) triple per
example, following the LLaVA stage-1 layout:

    [image placeholder] * num_patches  +  prompt tokens  +  caption tokens + eos  (+ padding)

`labels` masks out everything except the caption + eos span with
`IGNORE_INDEX`, so the loss only ever supervises next-token prediction of the
actual caption text.
"""

from customvlm.constants import IGNORE_INDEX


def _prompt_ids(tokenizer, prompt_template):
    ids = tokenizer(prompt_template, add_special_tokens=False)["input_ids"]
    # Gemma expects <bos> before the text; like PaliGemma it goes right after the image slots.
    if getattr(tokenizer, "bos_after_image", False):
        ids = [tokenizer.bos_token_id] + ids
    return ids


def build_example(tokenizer, image_token_id, num_patches, prompt_template, caption, max_text_len):
    prompt_ids = _prompt_ids(tokenizer, prompt_template)
    caption_ids = tokenizer(caption.strip(), add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    text_ids = (prompt_ids + caption_ids + [eos_id])[:max_text_len]
    pad_len = max_text_len - len(text_ids)
    prompt_len = min(len(prompt_ids), len(text_ids))  # in case truncation ate into the prompt

    input_ids = [image_token_id] * num_patches + text_ids + [pad_id] * pad_len
    labels = (
        [IGNORE_INDEX] * (num_patches + prompt_len)
        + text_ids[prompt_len:]
        + [IGNORE_INDEX] * pad_len
    )
    attention_mask = [1] * (num_patches + len(text_ids)) + [0] * pad_len

    return input_ids, labels, attention_mask


def build_generation_prefix(tokenizer, image_token_id, num_patches, prompt_template, max_text_len):
    """Same fixed-length layout as `build_example`, but stops after the prompt
    (no caption yet) -- the rest of the sequence is padding to be filled in
    token-by-token by `generate.py`. Returns (input_ids, attention_mask, prompt_len).
    """
    prompt_ids = _prompt_ids(tokenizer, prompt_template)
    pad_id = tokenizer.pad_token_id

    prompt_len = num_patches + len(prompt_ids)
    seq_len = num_patches + max_text_len
    pad_len = seq_len - prompt_len

    input_ids = [image_token_id] * num_patches + prompt_ids + [pad_id] * pad_len
    attention_mask = [1] * prompt_len + [0] * pad_len

    return input_ids, attention_mask, prompt_len
