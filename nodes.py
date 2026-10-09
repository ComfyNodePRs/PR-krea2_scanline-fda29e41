"""Krea2ScanlineAttention: MODEL -> MODEL patch that swaps Krea 2 DiT block attention for scanline attention."""
import logging

from comfy.ldm.krea2.model import SingleStreamDiT
import comfy.patcher_extension

from .scanline import ScanlineMask

GRID_KEY = "krea2_scanline_grid"
WRAPPER_KEY = "krea2_scanline"


def _grid_wrapper(executor, x, timesteps, context, attention_mask=None, ref_latents=None,
                  transformer_options={}, **kwargs):
    options = dict(transformer_options)
    options[GRID_KEY] = ((x.shape[-2] + 1) // 2, (x.shape[-1] + 1) // 2)
    return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)


class _Override:
    def __init__(self, scanline, previous):
        self.scanline, self.previous, self.warned = scanline, previous, False

    def dense(self, func, *args, **kwargs):
        if self.previous is not None:
            return self.previous(func, *args, **kwargs)
        return func(*args, **kwargs)

    def __call__(self, func, *args, **kwargs):
        options = kwargs.get("transformer_options") or {}
        grid = options.get(GRID_KEY)
        if (grid is None or "block_index" not in options or options.get("block_type") != "single"
                or kwargs.get("mask") is not None or not kwargs.get("skip_reshape", False)):
            return self.dense(func, *args, **kwargs)
        q, k, v = args[:3]
        txtlen = options["img_slice"][0]
        h, w = grid
        if q.shape[2] != txtlen + h * w or k.shape[1] != q.shape[1]:
            if not self.warned:
                logging.warning("[krea2-scanline] extra tokens (reference latents?): dense attention for this call")
                self.warned = True
            return self.dense(func, *args, **kwargs)
        return self.scanline.attend(q, k, v, txtlen, h, w)


class Krea2ScanlineAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "window": ("INT", {"default": 11, "min": 1, "max": 255, "step": 2,
                               "tooltip": "Odd number of latent-token rows each image token attends to."}),
            "tile_aligned": ("BOOLEAN", {"default": True,
                                         "tooltip": "Admit every pair in an active 128x128 tile (the trained graph)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/model_patches"
    DESCRIPTION = ("Krea 2 only: every DiT block head uses scanline attention (text global, image tokens "
                   "see +-window//2 rows). Pair with the scanline-distilled LoRA for good results.")

    def patch(self, model, enabled, window, tile_aligned):
        if not isinstance(model.model.diffusion_model, SingleStreamDiT):
            raise ValueError("Krea2ScanlineAttention supports Krea 2 models only")
        if not enabled:
            return (model,)
        if window % 2 != 1:
            raise ValueError("window must be odd")
        patched = model.clone()
        options = dict(patched.model_options.get("transformer_options", {}))
        options["optimized_attention_override"] = _Override(
            ScanlineMask(window, tile_aligned), options.get("optimized_attention_override"))
        patched.model_options["transformer_options"] = options
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _grid_wrapper)
        return (patched,)


NODE_CLASS_MAPPINGS = {"Krea2ScanlineAttention": Krea2ScanlineAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2ScanlineAttention": "Krea 2 Scanline Attention"}
