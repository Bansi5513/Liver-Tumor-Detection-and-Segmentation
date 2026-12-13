"""Step 2. Read the masks, build work/manifest.csv, and choose the pilot subset.
Needs only the liver and tumor masks (the CT files can be downloaded afterwards, for the chosen cases only).
Outputs: work/manifest.csv, work/chosen_cases.txt
Assumption: no patient ID is available, so one case = one patient (state this in the report)."""
import os, numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
from tqdm import tqdm
from common import load_cfg, list_cases, ensure, eq_diameter_mm

cfg = load_cfg(); ensure(cfg["work_dir"])
cases = list_cases(cfg)
def scan(args):
    cid, f = args
    row = dict(case=cid, has_ct=f["ct"] is not None, has_liver=f["liver"] is not None, has_tumor_file=f["tumor"] is not None)
    try:
        if f["liver"] and f["tumor"]:
            tu = nib.load(f["tumor"])
            z = tu.header.get_zooms()[:3]; vox = float(np.prod(z))
            tum = np.asanyarray(tu.dataobj) > 0              # the only expensive step: one mask per case
            n, diam = 0, np.array([])
            if tum.any():
                sl = ndimage.find_objects(tum.astype(np.uint8))[0]
                lab, n = ndimage.label(tum[sl])
                diam = eq_diameter_mm(np.asarray(ndimage.sum(tum[sl], lab, range(1, n + 1))) * vox)
            row.update(tumor_voxels=int(tum.sum()), n_tumors=int(n),
                       n_small=int((diam < cfg["small_tumor_mm"]).sum()), n_large=int((diam >= cfg["small_tumor_mm"]).sum()),
                       tumor_present=bool(n > 0), usable=True)   # empty liver masks are caught later, in 04_preprocess
        else:
            row.update(usable=False, tumor_present=False)
    except Exception as e:
        row.update(usable=False, tumor_present=False, error=str(e))
    return row

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(4, os.cpu_count() or 2)) as ex:
        rows = list(tqdm(ex.map(scan, list(cases.items())), total=len(cases)))
    if not rows:
        raise SystemExit(f"No case folders found in {cfg['raw_root']}. Run the mask download step first (01_download_subset.py --masks 4) and 00_inspect_layout.py.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg["work_dir"], "manifest.csv"), index=False)
    plan_file = os.path.join(cfg["work_dir"], "archive_plan.json")
    if os.path.exists(plan_file):   # keep only cases whose CT lives in a chunk we will download
        import json
        rngs = [x["range"] for x in json.load(open(plan_file))["image_archives"] if x["range"]]
        num = df["case"].str.extract(r"(\d+)$")[0].astype(float)
        df["in_chunks"] = [any(lo <= n <= hi for lo, hi in rngs) for n in num]
        df.loc[~df["in_chunks"], "usable"] = False
    df.to_csv(os.path.join(cfg["work_dir"], "manifest.csv"), index=False)
    ok = df[df["usable"] == True]
    pos, neg = ok[ok["tumor_present"]], ok[~ok["tumor_present"]]
    print(f"cases: {len(df)} | usable: {len(ok)} | tumor present: {len(pos)} | tumor absent: {len(neg)}")
    rs = np.random.RandomState(cfg["seed"])
    pick_pos = pos.sample(n=min(cfg["n_pos"], len(pos)), random_state=rs)
    pick_neg = neg.sample(n=min(cfg["n_neg"], len(neg)), random_state=rs)
    if len(pos) < cfg["n_pos"]:
        print(f"WARNING: only {len(pos)} liver-tumor cases available (wanted {cfg['n_pos']}). Using all of them.")
    chosen = pd.concat([pick_pos, pick_neg])["case"].tolist()
    open(os.path.join(cfg["work_dir"], "chosen_cases.txt"), "w").write("\n".join(chosen))
    print("chosen:", len(chosen), "->", os.path.join(cfg["work_dir"], "chosen_cases.txt"))
