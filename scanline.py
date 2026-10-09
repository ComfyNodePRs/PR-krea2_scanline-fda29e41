"""Tile-aligned scanline attention for ComfyUI's Krea 2 DiT blocks. Pure torch, no ComfyUI imports.

Reproduces the graph trained by RamTorchRun's ``krea2/model/local_attention.py``
(full_width=True, full_heads=0): text is a global prefix, an image token sees image
tokens within ``window // 2`` rows, and with ``tile_aligned`` every valid pair in an
active 128x128 tile is admitted. Training put the image at a 128-aligned offset (text
padded to 512); ComfyUI's text is unpadded, so ``attend`` re-pads text to a multiple of
128 and the tail to a multiple of 128, with pads masked out. Tiles are then identical.
"""
from collections import OrderedDict

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

TILE = 128

_flex = torch.compile(flex_attention, dynamic=False)


def _ceil(n):
    return (n + TILE - 1) // TILE * TILE


def layout(txtlen, h, w):
    """(prefix, padded length) of the 128-aligned sequence: text | pad | image | pad."""
    prefix = _ceil(txtlen)
    return prefix, _ceil(prefix + h * w)


@torch.no_grad()
def build_block_mask(txtlen, h, w, window, tile_aligned, device):
    if window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd integer")
    prefix, length = layout(txtlen, h, w)
    index = torch.arange(length, device=device)
    image = h * w
    valid = (index < txtlen) | ((index >= prefix) & (index < prefix + image))
    rows = ((index - prefix).clamp(0, image - 1) // w).to(torch.int32)
    radius = window // 2

    def scanline(b, head, q, kv):
        near = (rows[q] - rows[kv]).abs() <= radius
        return valid[q] & valid[kv] & ((q < prefix) | (kv < prefix) | near)

    mask = create_block_mask(scanline, 1, 1, length, length, device=device, BLOCK_SIZE=TILE)
    if tile_aligned:
        active = mask.to_dense().bool()[0, 0].clone()

        def tiled(b, head, q, kv):
            return valid[q] & valid[kv] & active[q // TILE, kv // TILE]

        mask = create_block_mask(tiled, 1, 1, length, length, device=device, BLOCK_SIZE=TILE)
    return mask


class ScanlineMask:
    """BlockMask cache plus the padded flex attention call."""

    def __init__(self, window=11, tile_aligned=True, cache_size=8):
        if window < 1 or window % 2 != 1:
            raise ValueError("window must be a positive odd integer")
        self.window, self.tile_aligned, self.cache_size = window, tile_aligned, cache_size
        self.cache = OrderedDict()

    def mask(self, txtlen, h, w, device):
        key = (str(device), txtlen, h, w)
        if key not in self.cache:
            self.cache[key] = build_block_mask(txtlen, h, w, self.window, self.tile_aligned, device)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def attend(self, q, k, v, txtlen, h, w):
        """q, k, v: [B, H, txtlen + h*w, D] (KV already expanded to H). Returns [B, L, H*D]."""
        if not q.is_cuda:
            raise ValueError("scanline attention requires CUDA")
        batch, heads, sequence, dim = q.shape
        image = h * w
        if sequence != txtlen + image:
            raise ValueError(f"sequence {sequence} != text {txtlen} + image {h}x{w}")
        prefix, length = layout(txtlen, h, w)

        def pad(x):
            out = x.new_zeros(batch, heads, length, dim)
            out[:, :, :txtlen] = x[:, :, :txtlen]
            out[:, :, prefix:prefix + image] = x[:, :, txtlen:]
            return out

        out = _flex(pad(q), pad(k), pad(v), block_mask=self.mask(txtlen, h, w, q.device))
        out = torch.cat((out[:, :, :txtlen], out[:, :, prefix:prefix + image]), dim=2)
        return out.transpose(1, 2).reshape(batch, sequence, heads * dim)
