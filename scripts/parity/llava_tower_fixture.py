"""Generates the SigLIP tower parity fixture for the Rust `image` tower.

Runs the transformers reference (fp32) over a seeded random image, dumping
every block boundary the Rust tower can compare against:
  hs[0]   = patch embedding + position embeddings
  hs[1..=26] = the 26 encoder layers' outputs
  last_hidden_state = post-LayerNorm (the tower's return value)
  projector = linear_2(gelu(linear_1(last_hidden_state)))

Usage:
  python scripts/parity/llava_tower_fixture.py [model-dir] [output-file]

Output is a raw little-endian f32 stream:
  u32 image_size, u32 token_count, u32 boundary_count,
  then boundary_count tensors of [tokens * 1152] (the projector boundary
  is [tokens * 896] and is written last), each preceded by a u32 element
  count. The first tensor is the raw channel-first pixels [3*384*384].
"""

import struct
import sys

import torch
from transformers import AutoModelForImageTextToText

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/benny/models/llava-ov-0.5b"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/llava_tower_fixture.bin"
IMAGE_SIZE = 384


def dump(handle, tensor):
    flat = tensor.detach().to(torch.float32).contiguous().flatten().tolist()
    handle.write(struct.pack("<I", len(flat)))
    handle.write(struct.pack(f"<{len(flat)}f", *flat))


def main():
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.float32
    )
    model.eval()
    generator = torch.Generator().manual_seed(42)
    pixels = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)

    with torch.no_grad():
        vision = model.model.vision_tower(
            pixels.unsqueeze(0), output_hidden_states=True
        )
        hidden_states = vision.hidden_states  # 27 entries: embedding + 26 layers
        last_hidden = vision.last_hidden_state  # post-LayerNorm
        projected = model.model.multi_modal_projector(last_hidden)

    boundaries = list(hidden_states) + [last_hidden, projected.squeeze(0)]
    with open(OUT, "wb") as handle:
        handle.write(struct.pack("<I", IMAGE_SIZE))
        handle.write(struct.pack("<I", hidden_states[0].shape[1]))
        handle.write(struct.pack("<I", len(boundaries) + 1))
        dump(handle, pixels)
        for tensor in boundaries:
            dump(handle, tensor)
    print(f"fixture written: {OUT} ({len(boundaries) + 1} tensors, {len(hidden_states)} hidden states)")


if __name__ == "__main__":
    main()
