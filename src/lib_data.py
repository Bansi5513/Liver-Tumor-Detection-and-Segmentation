"""Patch datasets. Reads the .npy files written by 04_preprocess.py (memory-mapped)."""
import os, numpy as np, torch
from torch.utils.data import Dataset

LIVER, TUMOR, SMALL = 1, 2, 4      # bits of the packed label array

def load_fine(pre_dir, cid):
    """Memory-mapped uint8 arrays: ct (0..255) and lab (bit 1 liver, bit 2 tumor, bit 4 small tumor)."""
    d = os.path.join(pre_dir, "fine")
    return {k: np.load(os.path.join(d, f"{cid}_{k}.npy"), mmap_mode="r") for k in ("ct", "lab")}

def decode_full(d):
    """Whole case in memory: ct float32 in 0..1 and separate uint8 masks."""
    lab = np.asarray(d["lab"])
    return dict(ct=np.asarray(d["ct"]).astype(np.float32) / 255.0, liver=((lab & LIVER) > 0).astype(np.uint8),
                tumor=((lab & TUMOR) > 0).astype(np.uint8), small=((lab & SMALL) > 0).astype(np.uint8))

def load_coarse(pre_dir, cid):
    d = os.path.join(pre_dir, "coarse")
    return {k: np.load(os.path.join(d, f"{cid}_{k}.npy"), mmap_mode="r") for k in ("ct", "liver")}

def crop_pad(arr, center, patch):
    out = np.zeros(patch, dtype=arr.dtype)
    src, dst = [], []
    for c, p, s in zip(center, patch, arr.shape):
        a = int(c) - p // 2; b = a + p
        sa, sb = max(a, 0), min(b, s)
        src.append(slice(sa, max(sb, sa))); dst.append(slice(sa - a, max(sb, sa) - a))
    out[tuple(dst)] = arr[tuple(src)]
    return out

def augment(ct, lab, rng):
    for ax in range(3):
        if rng.random() < 0.5:
            ct = np.flip(ct, ax); lab = np.flip(lab, ax)
    ct = ct * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)
    ct = ct + rng.normal(0, 0.01, ct.shape).astype(np.float32)
    return np.ascontiguousarray(ct), np.ascontiguousarray(lab)

class TumorPatchDataset(Dataset):
    """oversample=False: patch centres are random liver voxels (baseline M0).
    oversample=True:   with prob pos_ratio the centre is on a tumor (half of those on a small tumor)."""
    def __init__(self, ids, pre_dir, patch, n_items, oversample, pos_ratio=0.5, small_ratio=0.5, seed=0):
        self.ids, self.pre, self.patch, self.n = list(ids), pre_dir, tuple(patch), n_items
        self.oversample, self.pos_ratio, self.small_ratio, self.seed, self.epoch = oversample, pos_ratio, small_ratio, seed, 0
    def set_epoch(self, e): self.epoch = e
    def __len__(self): return self.n
    def _centre(self, rng, d):
        lab = np.asarray(d["lab"])
        tumor, small = (lab & TUMOR) > 0, (lab & SMALL) > 0
        if self.oversample and rng.random() < self.pos_ratio and tumor.any():
            m = small if (small.any() and rng.random() < self.small_ratio) else tumor
            idx = np.argwhere(m)
            c = idx[rng.integers(len(idx))] + rng.integers(-(np.array(self.patch) // 4), np.array(self.patch) // 4 + 1)
            return c
        idx = np.argwhere((lab & LIVER) > 0)
        return idx[rng.integers(len(idx))]
    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        cid = self.ids[rng.integers(len(self.ids))]
        d = load_fine(self.pre, cid)
        c = self._centre(rng, d)
        ct = crop_pad(d["ct"], c, self.patch).astype(np.float32) / 255.0
        lab = ((crop_pad(d["lab"], c, self.patch) & TUMOR) > 0).astype(np.float32)
        ct, lab = augment(ct, lab, rng)
        return torch.from_numpy(ct)[None], torch.from_numpy(lab)[None]

class LiverPatchDataset(Dataset):
    """Random crops of the coarse whole-body volumes for the liver ROI model."""
    def __init__(self, ids, pre_dir, patch, n_items, seed=0):
        self.ids, self.pre, self.patch, self.n, self.seed, self.epoch = list(ids), pre_dir, tuple(patch), n_items, seed, 0
    def set_epoch(self, e): self.epoch = e
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        d = load_coarse(self.pre, self.ids[rng.integers(len(self.ids))])
        if rng.random() < 0.8:
            idx = np.argwhere(d["liver"]); c = idx[rng.integers(len(idx))]
        else:
            c = np.array([rng.integers(s) for s in d["ct"].shape])
        ct = crop_pad(d["ct"], c, self.patch).astype(np.float32)
        lab = crop_pad(d["liver"], c, self.patch).astype(np.float32)
        ct, lab = augment(ct, lab, rng)
        return torch.from_numpy(ct)[None], torch.from_numpy(lab)[None]
