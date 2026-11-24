"""ROI-based rewrite of LayerStyle ImageBlendAdvanceV3 (MIT, chflame163 2024).

See licenses/LayerStyle-MIT.txt. Retains upstream's byte quantization, mask and
RGBA paste semantics rather than substituting conventional alpha compositing.
"""

import logging

import numpy as np
import torch
from PIL import Image

MODES = [
    "normal", "dissolve", "darken", "multiply", "color burn", "linear burn",
    "darker color", "lighten", "screen", "color dodge", "linear dodge(add)",
    "lighter color", "dodge", "overlay", "soft light", "hard light",
    "vivid light", "linear light", "pin light", "hard mix", "difference",
    "exclusion", "subtract", "divide", "hue", "saturation", "color",
    "luminosity", "grain extract", "grain merge",
]
SAMPLERS = {
    "lanczos": (Image.Resampling.LANCZOS, Image.Resampling.BICUBIC),
    "bicubic": (Image.Resampling.BICUBIC, Image.Resampling.BICUBIC),
    "hamming": (Image.Resampling.HAMMING, Image.Resampling.BILINEAR),
    "bilinear": (Image.Resampling.BILINEAR, Image.Resampling.BILINEAR),
    "box": (Image.Resampling.BOX, Image.Resampling.NEAREST),
    "nearest": (Image.Resampling.NEAREST, Image.Resampling.NEAREST),
}


def _pil(tensor):
    array = np.clip(tensor.detach().float().cpu().numpy() * 255, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return Image.fromarray(array)


def _tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255).unsqueeze(0)


def _rotate(image, angle, method, aa):
    # Mirrors upstream RGB sampling, but removes PIL -> tensor -> PIL roundtrips.
    image = image.convert("RGB")
    if angle in (0, 360):
        return image
    resize_filter, rotate_filter = SAMPLERS[method]
    if aa > 1:
        image = image.resize((image.width * aa, image.height * aa), resize_filter)
    image = image.rotate(angle, rotate_filter, expand=True, fillcolor=(0, 0, 0))
    if aa > 1:
        image = image.resize((image.width // aa, image.height // aa), resize_filter)
    return image


def _hsv(rgb):
    # Vectorized equivalent of upstream HSV conversion; float32 matches torch.
    rgb = rgb.astype(np.float32)
    maximum, minimum = rgb.max(-1), rgb.min(-1)
    delta = maximum - minimum
    safe_delta = np.where(delta != 0, delta, 1)
    r, g, b = np.moveaxis(rgb, -1, 0)
    hue = np.zeros_like(maximum)
    np.copyto(hue, ((g - b) / safe_delta) % 6, where=(r == maximum) & (delta != 0))
    np.copyto(hue, (b - r) / safe_delta + 2, where=(g == maximum) & (delta != 0))
    np.copyto(hue, (r - g) / safe_delta + 4, where=(b == maximum) & (delta != 0))
    return np.stack(((hue / 6) % 1, delta / np.where(maximum != 0, maximum, 1), maximum), -1)


def _rgb(hsv):
    h, s, v = np.moveaxis(hsv, -1, 0)
    c = v * s
    x = c * (1 - np.abs((h * 6) % 2 - 1))
    z = np.zeros_like(h)
    options = [(c, x, z), (x, c, z), (z, c, x), (z, x, c), (x, z, c), (c, z, x)]
    sector = np.minimum((h * 6).astype(int), 5)
    result = np.zeros_like(hsv)
    for i, values in enumerate(options):
        np.copyto(result, np.stack(values, -1), where=(sector == i)[..., None])
    return result + (v - c)[..., None]


def _blend(backdrop, source, mode, opacity, random_values=None):
    # Use the same small blend-modes library for its 14 modes. No imagefunc,
    # transformers, scipy, cv2, torchvision or LayerStyle runtime dependency.
    import blend_modes

    names = {
        "normal": "normal", "darken": "darken_only", "multiply": "multiply",
        "lighten": "lighten_only", "screen": "screen", "linear dodge(add)": "addition",
        "dodge": "dodge", "overlay": "overlay", "soft light": "soft_light",
        "hard light": "hard_light", "difference": "difference", "divide": "divide",
        "grain extract": "grain_extract", "grain merge": "grain_merge",
    }
    if mode in names:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = getattr(blend_modes, names[mode])(backdrop, source, opacity)
        return np.uint8(result)[..., :3]
    b, s = backdrop[..., :3] / 255, source[..., :3] / 255
    alpha = source[..., 3:4] / 255
    if mode == "dissolve":
        chosen = np.where((random_values < opacity * alpha[..., 0])[..., None], s, b)
        result = (1 - alpha) * b + alpha * chosen
    elif mode in ("hue", "saturation", "color", "luminosity"):
        bh, sh = _hsv(b), _hsv(s)
        channels = {"hue": [0], "saturation": [1], "color": [0, 1], "luminosity": [2]}[mode]
        bh[..., channels] = ((1 - opacity * alpha) * bh[..., channels]
                             + opacity * alpha * sh[..., channels])
        result = (1 - alpha) * b + alpha * _rgb(bh)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            if mode == "linear burn":
                mixed = b + s - 1
            elif mode in ("linear light", "hard mix"):
                mixed = b + 2 * s - 1
            elif mode == "color dodge":
                mixed = np.clip(b / (1 - s), 0, 1)
            elif mode == "color burn":
                mixed = np.clip(1 - (1 - b) / s, 0, 1)
            elif mode == "exclusion":
                mixed = b + s - 2 * b * s
            elif mode == "subtract":
                mixed = b - s
            elif mode == "vivid light":
                mixed = np.clip(np.where(s <= .5, b / (1 - 2 * s),
                                         1 - (1 - b) / (2 * s - .5)), 0, 1)
            elif mode == "pin light":
                mixed = np.where(s <= .5, np.minimum(b, 2 * s),
                                 np.maximum(b, 2 * (s - .5)))
            elif mode in ("darker color", "lighter color"):
                select = s.max(-1) < b.max(-1) if mode == "darker color" else s.max(-1) > b.max(-1)
                mixed = np.where(select[..., None], s, b)
            else:
                raise ValueError(f"Unknown blend mode: {mode}")
            if mode == "hard mix":
                mixed = np.round(np.clip((1 - alpha * opacity) * b + alpha * opacity * mixed, 0, 1))
            result = (1 - alpha * opacity) * b + alpha * opacity * mixed
    with np.errstate(invalid="ignore"):
        return (np.clip(result, 0, 1) * 255).astype(np.uint8)


class BimoImageBlendAdvanceFast:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer_image": ("IMAGE",),
                "invert_mask": ("BOOLEAN", {"default": True}),
                "blend_mode": (MODES,),
                "opacity": ("INT", {"default": 100, "min": 0, "max": 100, "step": 1}),
                "x_percent": ("FLOAT", {"default": 50, "min": -999, "max": 999, "step": .01}),
                "y_percent": ("FLOAT", {"default": 50, "min": -999, "max": 999, "step": .01}),
                "mirror": (["None", "horizontal", "vertical"],),
                "scale": ("FLOAT", {"default": 1, "min": .01, "max": 100, "step": .01}),
                "aspect_ratio": ("FLOAT", {"default": 1, "min": .01, "max": 100, "step": .01}),
                "rotate": ("FLOAT", {"default": 0, "min": -999999, "max": 999999, "step": .01}),
                "transform_method": (list(SAMPLERS),),
                "anti_aliasing": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1}),
            },
            "optional": {"background_image": ("IMAGE",), "layer_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "image_blend_advance_v2"
    CATEGORY = "图像/混合"

    def image_blend_advance_v2(
        self, layer_image, invert_mask, blend_mode, opacity, x_percent, y_percent,
        mirror, scale, aspect_ratio, rotate, transform_method, anti_aliasing,
        background_image=None, layer_mask=None,
    ):
        layers = [_pil(t) for t in layer_image]
        backgrounds = ([_pil(t).convert("RGBA") for t in background_image]
                       if background_image is not None
                       else [Image.new("RGBA", im.size) for im in layers])
        if layer_mask is None:
            masks = [im.getchannel("A") if im.mode == "RGBA" else Image.new("L", im.size, 255)
                     for im in layers]
        else:
            if layer_mask.ndim == 2:
                layer_mask = layer_mask.unsqueeze(0)
            masks = [_pil(1 - m if invert_mask else m).convert("L") for m in layer_mask]
        if not layers or not backgrounds or not masks:
            raise ValueError("图片或遮罩批次不能为空")
        results, result_masks = [], []
        # Reuse transformations when a shorter layer/mask batch repeats.
        transformed = {}
        for i in range(max(len(layers), len(backgrounds), len(masks))):
            li, mi = min(i, len(layers) - 1), min(i, len(masks) - 1)
            canvas = backgrounds[min(i, len(backgrounds) - 1)].copy()
            if (li, mi) not in transformed:
                layer, mask = layers[li], masks[mi]
                if mask.size != layer.size:
                    logging.warning("BimoImageBlendAdvanceFast mask mismatch, dropped!")
                    mask = Image.new("L", layer.size, 255)
                mask = mask.convert("RGBA")
                if mirror != "None":
                    flip = Image.Transpose.FLIP_LEFT_RIGHT if mirror == "horizontal" else Image.Transpose.FLIP_TOP_BOTTOM
                    layer, mask = layer.transpose(flip), mask.transpose(flip)
                size = (max(1, int(layer.width * scale)), max(1, int(layer.height * scale * aspect_ratio)))
                # Upstream initial resize uses Pillow's default BICUBIC.
                layer, mask = layer.resize(size), mask.resize(size)
                layer = _rotate(layer, rotate, transform_method, anti_aliasing)
                mask = _rotate(mask, rotate, transform_method, anti_aliasing).convert("L")
                transformed[li, mi] = layer, mask
            layer, mask = transformed[li, mi]
            x = int(canvas.width * x_percent / 100 - layer.width / 2)
            y = int(canvas.height * y_percent / 100 - layer.height / 2)
            full_mask = Image.new("L", canvas.size, 0)
            full_mask.paste(mask, (x, y))
            left, top = max(0, x), max(0, y)
            right, bottom = min(canvas.width, x + layer.width), min(canvas.height, y + layer.height)
            random_values = None
            if blend_mode == "dissolve":
                # Preserve seeded upstream random stream, including off-canvas pixels.
                random_values = np.random.random((canvas.height, canvas.width))[top:bottom, left:right]
            if right > left and bottom > top:
                rect = (left, top, right, bottom)
                b = np.asarray(canvas.crop(rect), dtype=float)
                s = np.asarray(layer.crop((left - x, top - y, right - x, bottom - y)).convert("RGBA"), dtype=float)
                rgb = _blend(b, s, blend_mode, opacity / 100, random_values)
                # Original pastes RGB into RGBA with the transformed mask.
                canvas.paste(Image.fromarray(rgb), (left, top), full_mask.crop(rect))
            results.append(_tensor(canvas))
            result_masks.append(_tensor(full_mask))
        return torch.cat(results), torch.cat(result_masks)


NODE_CLASS_MAPPINGS = {"BimoImageBlendAdvanceFast": BimoImageBlendAdvanceFast}
NODE_DISPLAY_NAME_MAPPINGS = {"BimoImageBlendAdvanceFast": "图片高级混合 · Fast"}
