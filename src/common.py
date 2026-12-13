"""Shared helpers: config, file discovery, small-tumor definition."""
import glob, os, yaml
import numpy as np

def load_cfg(path=None):
    path = path or os.environ.get("LIVER_CFG", "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)

def find_one(case_dir, patterns):
    for pat in patterns:
        hits = glob.glob(os.path.join(case_dir, pat))
        if hits:
            return sorted(hits)[0]
    return None

def list_cases(cfg):
    """Return {case_id: {'ct':..., 'liver':..., 'tumor':...}} for every folder under raw_root.
    Handles both <root>/<case>/ct.nii.gz and a split layout
    (<root>/image_only/<case>/ct.nii.gz + <root>/mask_only/<case>/...)."""
    root = cfg["raw_root"]
    out = {}
    cand = [d for d in sorted(glob.glob(os.path.join(root, "*"))) if os.path.isdir(d)]
    for d in cand:
        cid = os.path.basename(d)
        if cid in ("image_only", "mask_only"):
            continue
        out[cid] = dict(
            ct=find_one(d, cfg["ct_patterns"]),
            liver=find_one(d, cfg["liver_patterns"]),
            tumor=find_one(d, cfg["tumor_patterns"]),
        )
    for sub in ("image_only", "mask_only"):
        for d in sorted(glob.glob(os.path.join(root, sub, "*"))):
            cid = os.path.basename(d)
            e = out.setdefault(cid, dict(ct=None, liver=None, tumor=None))
            if sub == "image_only" and e["ct"] is None:
                e["ct"] = find_one(d, ["ct.nii.gz"])
            if sub == "mask_only":
                e["liver"] = e["liver"] or find_one(d, cfg["liver_patterns"])
                e["tumor"] = e["tumor"] or find_one(d, cfg["tumor_patterns"])
    return out

def eq_diameter_mm(volume_mm3):
    return (6.0 * volume_mm3 / np.pi) ** (1.0 / 3.0)

def ensure(path):
    os.makedirs(path, exist_ok=True)
    return path

def pre_dir(cfg):
    """Folder with the preprocessed arrays (can live on a big scratch disk, separate from results)."""
    return os.path.join(cfg.get("scratch_dir", cfg["work_dir"]), "pre")

def tmp_dir(cfg):
    return os.path.join(cfg.get("scratch_dir", cfg["work_dir"]), "tmp_dl")
