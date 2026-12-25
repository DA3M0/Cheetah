"""Generates the FULL-MODEL logits parity fixture for the llava splice.

The ultimate cross-check (Part E6): the complete LLaVA-OneVision forward —
vision tower + projector + masked-scatter + Qwen2 decoder — over a fixed
token stream and image, dumping the last-position logits the engine's
image path must reproduce.

Token stream: the qwen chat template wrapped around "<image>Describe this
picture." with the <image> token expanded to 729 copies (the 27×27 grid),
i.e. exactly the stream cheetah's forward_with_images receives.

Usage:
  python scripts/parity/llava_full_logits_fixture.py [model-dir] [out-prefix]

Writes <out-prefix>.logits (raw f32 LE, vocab floats) and
<out-prefix>.meta.json (the token ids, the pixel seed, dims).
"""

import json
import struct
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/benny/models/llava-ov-0.5b"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/llava_full"
IMAGE_SIZE = 384
GRID = IMAGE_SIZE // 14  # 27
TOKENS_PER_IMAGE = GRID * GRID  # 729


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.float32)
    model.eval()

    # The qwen-style turn, exactly as the engine renders it: system + user
    # turn with the image placeholder before the text.
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<image>Describe this picture.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    image_token = tokenizer.convert_tokens_to_ids("<image>")
    # Expand the single <image> placeholder into the 729-token span.
    stream = []
    for token in ids:
        if token == image_token:
            stream.extend([image_token] * TOKENS_PER_IMAGE)
        else:
            stream.append(token)

    generator = torch.Generator().manual_seed(42)
    pixels = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)

    # The manual pipeline — exactly cheetah's splice semantics (the HF
    # wrapper's AnyRes packing is deferred for v1): vision tower → feature
    # select (full) → projector → masked-scatter into the embedding stream →
    # language decoder over inputs_embeds.
    with torch.no_grad():
        vision = model.model.vision_tower(pixels.unsqueeze(0))
        features = vision.last_hidden_state.squeeze(0)  # [729, 1152], post-LN
        projected = model.model.multi_modal_projector(features)  # [729, 896]
        embedded = model.model.language_model.embed_tokens(
            torch.tensor([stream])
        ).squeeze(0)  # [seq, 896]
        image_positions = [i for i, t in enumerate(stream) if t == image_token]
        assert len(image_positions) == TOKENS_PER_IMAGE
        embedded[image_positions] = projected
        decoder_out = model.model.language_model(
            inputs_embeds=embedded.unsqueeze(0)
        )
        logits = model.lm_head(decoder_out.last_hidden_state[0, -1])

    with open(f"{OUT}.pixels", "wb") as handle:
        flat = pixels.flatten().tolist()
        handle.write(struct.pack(f"<{len(flat)}f", *flat))
    with open(f"{OUT}.logits", "wb") as handle:
        flat = logits.to(torch.float32).flatten().tolist()
        handle.write(struct.pack(f"<{len(flat)}f", *flat))
    meta = {
        "token_count": len(stream),
        "image_token": image_token,
        "tokens_per_image": TOKENS_PER_IMAGE,
        "tokens": stream,
        "vocab": len(flat),
        "pixel_seed": 42,
    }
    with open(f"{OUT}.meta.json", "w") as handle:
        json.dump(meta, handle)
    print(f"logits: {len(flat)} floats over {len(stream)} tokens (image token {image_token})")


if __name__ == "__main__":
    main()
