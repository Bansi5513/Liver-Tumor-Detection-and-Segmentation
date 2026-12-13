"""Step 4. Preprocess every chosen case whose CT is on disk (worker processes, each CT is read only once).
Per case it saves (<scratch>/pre/fine and <scratch>/pre/coarse):
  fine:   ct (uint8, 0-255 = clipped HU window), lab (uint8 bits: 1 liver, 2 tumor, 4 small tumor), meta.json
          -> cropped to the liver box + margin, at cfg.spacing
  coarse: ct (float16, 0-1), liver -> whole volume at cfg.coarse_spacing (for the liver ROI model)
meta.json keeps the original image properties (shape, spacing, HU stats, tumor sizes) so the EDA needs no CT files.
  --delete-raw   delete each CT file after it was preprocessed successfully (saves disk space); CTs of test cases are kept
Problems are appended to work/preprocess_issues.csv (these are the cases you drop; report them in the EDA issue log)."""
import argparse, json, os, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
from tqdm import tqdm
from common import load_cfg, list_cases, ensure, pre_dir, eq_diameter_mm
from lib_proc import load_canonical, resample, normalize, to_u8, bbox, small_tumor_mask
from lib_data import LIVER, TUMOR, SMALL

cfg = load_cfg()
fine_dir = ensure(os.path.join(pre_dir(cfg), "fine"))
coarse_dir = ensure(os.path.join(pre_dir(cfg), "coarse"))

def load_arr(path, mask):
    img = load_canonical(path)
    arr = np.asanyarray(img.dataobj)
    return (arr > 0).astype(np.uint8) if mask else arr.astype(np.float32), img.header.get_zooms()[:3]

def process(args):
    cid, f, delete_raw = args     # delete_raw is False for test cases: the end-to-end test reads their original CT
    if not (f and f["ct"] and f["liver"] and f["tumor"]):
        return cid, None                               # CT not downloaded (yet): handled later
    if os.path.exists(os.path.join(fine_dir, f"{cid}_meta.json")):
        if delete_raw and os.path.exists(f["ct"]): os.remove(f["ct"])
        return cid, None
    try:
        ct, z = load_arr(f["ct"], False)
        liver, _ = load_arr(f["liver"], True); tumor, _ = load_arr(f["tumor"], True)
        if not (ct.shape == liver.shape == tumor.shape):
            return cid, f"shape mismatch {ct.shape} {liver.shape} {tumor.shape}"
        if liver.sum() == 0:
            return cid, "empty liver mask"
        vox_ml = float(np.prod(z)) / 1000.0
        # ---- properties of the ORIGINAL image for the EDA ----
        lab_t, n_t = ndimage.label(tumor)
        t_vol = (np.asarray(ndimage.sum(tumor, lab_t, range(1, n_t + 1))) * vox_ml).tolist() if n_t else []
        meta = dict(orig_shape=list(ct.shape), zooms=[float(v) for v in z], hu_min=float(ct.min()), hu_max=float(ct.max()),
                    liver_volume_ml=float(liver.sum()) * vox_ml, liver_hu_mean=float(ct[liver > 0].mean()),
                    n_tumors=int(n_t), tumor_vol_ml=t_vol, tumor_hu_mean=float(ct[tumor > 0].mean()) if n_t else None)
        # ---- coarse, whole volume (liver ROI model) ----
        np.save(os.path.join(coarse_dir, f"{cid}_ct.npy"), normalize(resample(ct, z, cfg["coarse_spacing"], 1), cfg["hu_clip"]).astype(np.float16))
        np.save(os.path.join(coarse_dir, f"{cid}_liver.npy"), resample(liver, z, cfg["coarse_spacing"], 0))
        # ---- fine, crop to the liver box first (much faster than resampling the whole volume) ----
        margin = np.ceil(cfg["roi_margin_mm"] / np.asarray(z)).astype(int)
        sl = bbox(liver, margin, ct.shape)
        ctf = to_u8(resample(ct[sl], z, cfg["spacing"], 1), cfg["hu_clip"])
        lf = resample(liver[sl], z, cfg["spacing"], 0)
        tf = resample(tumor[sl], z, cfg["spacing"], 0)
        tf = (tf * ((lf > 0) | (tf > 0))).astype(np.uint8)
        small = small_tumor_mask(tf, cfg["spacing"], cfg["small_tumor_mm"])
        lab = (lf > 0).astype(np.uint8) * LIVER | (tf > 0).astype(np.uint8) * TUMOR | (small > 0).astype(np.uint8) * SMALL
        np.save(os.path.join(fine_dir, f"{cid}_ct.npy"), ctf)
        np.save(os.path.join(fine_dir, f"{cid}_lab.npy"), lab.astype(np.uint8))
        meta.update(fine_shape=list(ctf.shape), tumor_voxels_fine=int((tf > 0).sum()), small_voxels_fine=int((small > 0).sum()))
        json.dump(meta, open(os.path.join(fine_dir, f"{cid}_meta.json"), "w"))   # written last = marks the case as done
        if delete_raw:
            os.remove(f["ct"])
        return cid, None
    except Exception as e:
        return cid, f"error: {e}"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--delete-raw", action="store_true"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    chosen = [l.strip() for l in open(os.path.join(cfg["work_dir"], "chosen_cases.txt")) if l.strip()]
    cases = list_cases(cfg)
    sp_path = os.path.join(cfg["work_dir"], "splits.csv")
    test_ids = set(pd.read_csv(sp_path).query("split == 'test'").case) if os.path.exists(sp_path) else set()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(tqdm(ex.map(process, [(c, cases.get(c), a.delete_raw and c not in test_ids) for c in chosen]), total=len(chosen)))
    issues = [(c, m) for c, m in res if m]
    path = os.path.join(cfg["work_dir"], "preprocess_issues.csv")
    old = pd.read_csv(path) if os.path.exists(path) and os.path.getsize(path) > 5 else pd.DataFrame(columns=["case", "issue"])
    pd.concat([old, pd.DataFrame(issues, columns=["case", "issue"])]).drop_duplicates("case", keep="last").to_csv(path, index=False)
    done = sum(os.path.exists(os.path.join(fine_dir, f"{c}_meta.json")) for c in chosen)
    print(f"done. preprocessed so far: {done}/{len(chosen)} | new issues: {len(issues)} (see work/preprocess_issues.csv)")
