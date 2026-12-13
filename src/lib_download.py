"""Helpers for AbdomenAtlas 3.0 Mini, which is stored as big tar.gz archives
(image_only/AbdomenAtlas3_images_BDMAP_BDMAP_00000001_BDMAP_00000232.tar.gz holds 232 cases, about 14 GB).
We download one archive at a time, extract only the files we need, then delete the archive."""
import os, re, shutil, tarfile
import numpy as np

ID_RE = re.compile(r"BDMAP_[A-Z]?\d+")
RANGE_RE = re.compile(r"BDMAP_(\d+)_BDMAP_(\d+)")

def archive_range(name):
    m = RANGE_RE.search(os.path.basename(name))
    return (int(m.group(1)), int(m.group(2))) if m else None

def case_number(case_id):
    m = re.search(r"(\d+)$", case_id)
    return int(m.group(1)) if m else None

def pick_evenly(items, n):
    items = sorted(items)
    if n >= len(items):
        return items
    idx = sorted(set(np.linspace(0, len(items) - 1, n).round().astype(int)))
    return [items[i] for i in idx]

def overlaps(r1, r2):
    return r1 is not None and r2 is not None and r1[0] <= r2[1] and r2[0] <= r1[1]

def extract_wanted(tar_path, keep_fn, out_root, show=12):
    """keep_fn(case_id, basename) -> relative destination path, or None to skip.
    Returns (number of files written, Counter of basenames seen)."""
    import collections
    seen, n_written, shown = collections.Counter(), 0, 0
    with tarfile.open(tar_path, "r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            if shown < show:
                print("   member:", m.name); shown += 1
            cid = ID_RE.search(m.name)
            base = os.path.basename(m.name)
            seen[base] += 1
            if not cid:
                continue
            dest = keep_fn(cid.group(0), base)
            if dest is None:
                continue
            path = os.path.join(out_root, dest)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as out:
                shutil.copyfileobj(tar.extractfile(m), out)
            n_written += 1
    return n_written, seen

def mask_keep_fn(wanted_names):
    def f(cid, base):
        return os.path.join(cid, "segmentations", base) if base in wanted_names else None
    return f

def image_keep_fn(chosen):
    chosen = set(chosen)
    def f(cid, base):
        return os.path.join(cid, "ct.nii.gz") if (base == "ct.nii.gz" and cid in chosen) else None
    return f
