"""Segmentation and lesion-level metrics (numpy)."""
import numpy as np
from scipy import ndimage
from common import eq_diameter_mm

def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s

def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u

def hd95(a, b, spacing):
    a, b = a.astype(bool), b.astype(bool)
    if not a.any() or not b.any():
        return np.nan
    sl = ndimage.find_objects((a | b).astype(np.uint8))[0]     # crop to the box around both masks: same result, much faster on whole CTs
    a, b = a[sl], b[sl]
    sa = a ^ ndimage.binary_erosion(a); sb = b ^ ndimage.binary_erosion(b)
    d_to_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    d_to_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    return float(np.percentile(np.concatenate([d_to_b[sa], d_to_a[sb]]), 95))

def lesion_stats(gt, pred, spacing, small_mm, iou_thr=0.1):
    """A GT tumor is detected if some predicted component has IoU >= iou_thr with it.
    A predicted component that matches no GT tumor is a false positive."""
    gl, gn = ndimage.label(gt); pl, pn = ndimage.label(pred)
    out = dict(n_gt=gn, n_det=0, n_small=0, n_small_det=0, n_large=0, n_large_det=0, n_pred=pn, tp_pred=0, fp=0,
               n_lt10=0, n_lt10_det=0, n_10_20=0, n_10_20_det=0, n_ge20=0, n_ge20_det=0)
    if gn == 0:
        out["fp"] = pn
        return out
    sg = np.asarray(ndimage.sum(gt, gl, range(1, gn + 1)))
    sp = np.asarray(ndimage.sum(pred, pl, range(1, pn + 1))) if pn else np.array([])
    diam = eq_diameter_mm(sg * float(np.prod(spacing)))
    matched = set()
    for i in range(1, gn + 1):
        ov = pl[gl == i]; ov = ov[ov > 0]
        hit = False
        for j in np.unique(ov):
            inter = float((ov == j).sum())
            if inter / (sg[i - 1] + sp[j - 1] - inter) >= iou_thr:
                hit = True; matched.add(int(j))
        is_small = diam[i - 1] < small_mm
        b = "lt10" if diam[i - 1] < 10 else ("10_20" if diam[i - 1] < 20 else "ge20")
        out["n_small" if is_small else "n_large"] += 1
        out[f"n_{b}"] += 1
        if hit:
            out["n_det"] += 1
            out["n_small_det" if is_small else "n_large_det"] += 1
            out[f"n_{b}_det"] += 1
    out["tp_pred"] = len(matched); out["fp"] = pn - len(matched)
    return out
