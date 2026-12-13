"""Preprocessing helpers shared by 04_preprocess.py and 07_evaluate.py."""
import numpy as np, nibabel as nib
from scipy import ndimage
from common import eq_diameter_mm

def load_canonical(path):
    return nib.as_closest_canonical(nib.load(path))

def resample(arr, zooms, spacing, order):
    factor = np.asarray(zooms[:3], float) / np.asarray(spacing, float)
    if np.allclose(factor, 1.0, atol=1e-3):
        return arr
    return ndimage.zoom(arr, factor, order=order, mode="nearest")

def load_ct(path, spacing):
    img = load_canonical(path)
    zooms = img.header.get_zooms()[:3]
    arr = img.get_fdata(dtype=np.float32)
    return resample(arr, zooms, spacing, order=1), arr.shape

def load_mask(path, spacing):
    img = load_canonical(path)
    zooms = img.header.get_zooms()[:3]
    arr = (np.asanyarray(img.dataobj) > 0).astype(np.uint8)
    return resample(arr, zooms, spacing, order=0), arr.shape

def to_u8(ct, hu_clip):
    """HU -> 0..255 (about 1.4 HU per step for the default window). Saves 4x disk space and makes training and testing identical."""
    lo, hi = hu_clip
    return np.round((np.clip(ct, lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)

def normalize(ct, hu_clip):
    return (to_u8(ct, hu_clip).astype(np.float32) / 255.0)

def bbox(mask, margin_vox, shape):
    sl = ndimage.find_objects((np.asarray(mask) > 0).astype(np.uint8))[0]
    lo = np.maximum(np.array([s.start for s in sl]) - margin_vox, 0)
    hi = np.minimum(np.array([s.stop for s in sl]) + margin_vox, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))

def small_tumor_mask(tumor, spacing, small_mm):
    lab, n = ndimage.label(tumor)
    small = np.zeros_like(tumor, dtype=np.uint8)
    if n == 0:
        return small
    vox = float(np.prod(spacing))
    sizes = ndimage.sum(tumor, lab, range(1, n + 1)) * vox
    for i, v in enumerate(sizes, start=1):
        if eq_diameter_mm(v) < small_mm:
            small[lab == i] = 1
    return small

def load_full_case(files, cfg):
    """Full (uncropped) fine-spacing volumes of one case, used for end-to-end testing."""
    ct, shp = load_ct(files["ct"], cfg["spacing"])
    liver, s1 = load_mask(files["liver"], cfg["spacing"])
    tumor, s2 = load_mask(files["tumor"], cfg["spacing"])
    if not (shp == s1 == s2):
        raise ValueError(f"CT/mask shape mismatch {shp} {s1} {s2}")
    return normalize(ct, cfg["hu_clip"]), liver, tumor

def load_coarse_ct(files, cfg):
    ct, _ = load_ct(files["ct"], cfg["coarse_spacing"])
    return normalize(ct, cfg["hu_clip"])
