
import numpy as np
from typing import Optional, Tuple

def rss(arr: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    return np.sqrt(np.maximum(np.sum((arr.real**2 + arr.imag**2), axis=axis), eps))

def _center_from_shape(shape: Tuple[int, int]) -> Tuple[float, float]:
    H, W = shape
    return (H - 1) / 2.0, (W - 1) / 2.0

def circular_mask(shape: Tuple[int, int],
                  center: Optional[Tuple[float, float]] = None,
                  radius: Optional[float] = None) -> np.ndarray:
    H, W = shape
    if center is None:
        cy, cx = _center_from_shape((H, W))
    else:
        cy, cx = center
    if radius is None:
        radius = 0.5 * min(H, W)
    yy, xx = np.ogrid[:H, :W]
    R2 = (yy - cy)**2 + (xx - cx)**2
    return R2 <= radius**2

def cosine_taper_mask(mask: np.ndarray, width: int = 8) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt as edt
    d_in = edt(mask)
    d_out = edt(~mask)
    signed = d_in - d_out
    tr = np.clip((width - np.abs(signed)) / max(width, 1e-6), 0.0, 1.0)
    soft = np.where(np.abs(signed) < width, 0.5 * (1 + np.cos(np.pi * (1 - tr))), (signed > 0).astype(float))
    return soft

def estimate_radius(ref_maps: np.ndarray,
                    thresh: float = 0.05,
                    use_cardinals: bool = True) -> float:
    assert ref_maps.ndim == 3, "Expected (H, W, C)"
    H, W, _ = ref_maps.shape
    cy, cx = _center_from_shape((H, W))
    m = rss(ref_maps)
    m = m / (np.max(m) + 1e-12)
    support = m > thresh

    if use_cardinals:
        cyi, cxi = int(round(cy)), int(round(cx))
        rL = cxi - np.argmax(support[cyi, :cxi][::-1] == 0) if np.any(~support[cyi, :cxi]) else cxi
        rR = np.argmax(support[cyi, cxi:] == 0) if np.any(~support[cyi, cxi:]) else (W - cxi - 1)
        rU = cyi - np.argmax(support[:cyi, cxi][::-1] == 0) if np.any(~support[:cyi, cxi]) else cyi
        rD = np.argmax(support[cyi:, cxi] == 0) if np.any(~support[cyi:, cxi]) else (H - cyi - 1)
        r_pix = float(min(rL, rR, rU, rD))
    else:
        rmax = int(0.5 * min(H, W))
        r_pix = rmax
        for ang in np.linspace(0, 2*np.pi, 720, endpoint=False):
            dx, dy = np.cos(ang), np.sin(ang)
            r_here = rmax
            for r in range(1, rmax):
                y = int(round(cy + dy * r))
                x = int(round(cx + dx * r))
                if y < 0 or y >= H or x < 0 or x >= W or not support[y, x]:
                    r_here = r - 1
                    break
            r_pix = min(r_pix, r_here)
    return max(r_pix - 2.0, 0.0)

def normalize_maps_unit_rss(S: np.ndarray, mask: Optional[np.ndarray] = None, eps: float = 1e-8) -> np.ndarray:
    assert S.ndim == 3, "Expected (H, W, C)"
    scale = rss(S)
    if mask is not None:
        scale = np.where(mask, scale, 1.0)
    scale = np.maximum(scale, eps)
    Sn = S / scale[..., None]
    return Sn

def crop_with_circle(S: np.ndarray,
                     radius: Optional[float] = None,
                     center: Optional[Tuple[float, float]] = None,
                     soft_width: Optional[int] = 0):
    H, W, _ = S.shape
    if center is None:
        center = _center_from_shape((H, W))
    if radius is None:
        radius = 0.5 * min(H, W)
    hard = circular_mask((H, W), center=center, radius=radius)
    if soft_width and soft_width > 0:
        soft = cosine_taper_mask(hard, width=int(soft_width))
        Sc = S * soft[..., None]
        return Sc, soft
    else:
        Sc = S * hard[..., None]
        return Sc, hard

def crop_and_normalize_like_ref(S_my: np.ndarray,
                                radius: float,
                                center: Optional[Tuple[float, float]] = None,
                                soft_width: int = 8) -> np.ndarray:
    Sc, soft = crop_with_circle(S_my, radius=radius, center=center, soft_width=soft_width)
    mask_core = soft > 0.5 if isinstance(soft, np.ndarray) else soft
    return normalize_maps_unit_rss(Sc, mask=mask_core)

def crop_and_normalize_auto(S_my: np.ndarray,
                            thresh: float = 0.05,
                            soft_width: int = 8,
                            return_mask: bool = False):
    r = estimate_radius(S_my, thresh=thresh, use_cardinals=True)
    Sc, soft = crop_with_circle(S_my, radius=r, soft_width=soft_width)
    mask_core = soft > 0.5 if isinstance(soft, np.ndarray) else soft
    Sfix = normalize_maps_unit_rss(Sc, mask=mask_core)
    if return_mask:
        return Sfix, r, soft
    return Sfix, r
