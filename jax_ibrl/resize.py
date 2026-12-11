"""Torch-free replica of torchvision `Resize(size, BICUBIC, antialias=True)` for uint8 HWC images.

torch implements antialiased bicubic as a separable filter (Keys cubic, a=-0.5, support scaled by
the downsampling factor, weights normalised per output pixel). We precompute the two weight
matrices once and apply them as `Wh @ img @ Ww^T` in float32, then round + clamp like torch.
"""
import functools
import numpy as np


def _cubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    x = np.abs(x)
    out = np.zeros_like(x)
    m1 = x < 1.0
    m2 = (x >= 1.0) & (x < 2.0)
    out[m1] = ((a + 2) * x[m1] - (a + 3)) * x[m1] * x[m1] + 1
    out[m2] = (((x[m2] - 5) * x[m2] + 8) * x[m2] - 4) * a
    return out


@functools.lru_cache(maxsize=8)
def aa_bicubic_weights(in_size: int, out_size: int) -> np.ndarray:
    """[out_size, in_size] weight matrix, same construction as aten's _compute_weights_aa."""
    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    w = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        js = np.arange(xmax, dtype=np.float64)
        ws = _cubic((js + xmin - center + 0.5) * invscale)
        total = ws.sum()
        if total != 0:
            ws = ws / total
        w[i, xmin : xmin + xmax] = ws
    return w.astype(np.float32)


def resize_uint8_hwc(img: np.ndarray, out_size: int) -> np.ndarray:
    h, w, _ = img.shape
    wh = aa_bicubic_weights(h, out_size)
    ww = aa_bicubic_weights(w, out_size)
    x = img.astype(np.float32)
    x = np.einsum("oh,hwc->owc", wh, x)  # vertical pass
    x = np.einsum("pw,owc->opc", ww, x)  # horizontal pass
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
