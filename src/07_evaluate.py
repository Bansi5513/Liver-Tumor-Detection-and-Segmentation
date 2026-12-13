"""Step 7. Test-set evaluation (run once, after all choices are made on the validation set).

  python 07_evaluate.py --models m0_s0 m3_s0 --liver-ckpt work/ckpt/liver.pt --compare m0_s0 m3_s0

Two ROI settings are reported for every model:
  gt_liver    liver ROI from the ground-truth mask  (upper bound)
  pred_liver  liver ROI predicted by the liver model (realistic, end-to-end)
Outputs in work/results/: per_case.csv, summary.csv, bootstrap.csv, figures."""
import argparse, os, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from common import load_cfg, list_cases, ensure, pre_dir
from lib_proc import load_full_case, load_coarse_ct, bbox
from lib_model import build_model, predict_volume, postprocess_tumor, largest_component, upsample_nearest
from lib_metrics import dice, iou, hd95, lesion_stats

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True, help="checkpoint names without .pt, e.g. m0_s0 m3_s0")
ap.add_argument("--liver-ckpt", default=None)
ap.add_argument("--split", default="test")
ap.add_argument("--compare", nargs=2, default=None)
ap.add_argument("--tta", action="store_true", help="flip test-time augmentation (4x slower)")
ap.add_argument("--both-rois", action="store_true", help="also report the ground-truth liver ROI (upper bound)")
ap.add_argument("--thr", default="auto", help="probability threshold, or auto = tuned on the validation split")
ap.add_argument("--ensemble", action="store_true", help="also report 'ens' = the average of all given models (its threshold is tuned on the validation split)")
ap.add_argument("--deadline-min", type=float, default=None, help="do not start new test cases after this many minutes; the cases done so far are reported")
a = ap.parse_args(); cfg = load_cfg()
import time; T_START = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = ensure(os.path.join(cfg["work_dir"], "results")); figd = ensure(os.path.join(out, "figures"))

def load_ckpt(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = build_model(ck["arch"], channels=ck.get("channels")).to(dev); m.load_state_dict(ck["model"])
    if not all(torch.isfinite(p).all().item() for p in m.parameters()):
        raise SystemExit(f"{path} contains NaN weights (its training broke). Train this model again.")
    return m.eval()

from lib_data import load_fine, decode_full
import json

def tune_threshold(model_list):
    """Pick the probability threshold on the VALIDATION split only (no test data is touched)."""
    pre = pre_dir(cfg)
    sp_ = pd.read_csv(os.path.join(cfg["work_dir"], "splits.csv"))
    vids = [c for c in sp_[sp_.split == "val"].case if os.path.exists(os.path.join(pre, "fine", f"{c}_lab.npy"))]
    items = []
    for c in vids:
        d = decode_full(load_fine(pre, c))
        prob = np.mean([predict_volume(m_, d["ct"], cfg["patch_size"], dev, overlap=0.25, tta=a.tta) for m_ in model_list], axis=0)
        items.append((prob.astype(np.float16), d["liver"], d["tumor"]))
    best = (-9.0, 0.5)
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        dd, nf = [], []
        for p_, l_, g_ in items:
            pr = postprocess_tumor(p_, l_, t, cfg["min_component_voxels"])
            if g_.any(): dd.append(dice(pr, g_))
            else: nf.append(float(pr.any()))
        sc = (np.mean(dd) if dd else 0.0) - 0.05 * (np.mean(nf) if nf else 0.0)
        if sc > best[0]: best = (sc, t)
    return best[1]

models = {n: load_ckpt(os.path.join(cfg["work_dir"], "ckpt", f"{n}.pt")) for n in a.models}
liver_model = load_ckpt(a.liver_ckpt) if a.liver_ckpt else None
thr = {n: (tune_threshold([m]) if a.thr == "auto" else float(a.thr)) for n, m in models.items()}
if a.ensemble and len(models) > 1:
    thr["ens"] = tune_threshold(list(models.values())) if a.thr == "auto" else float(a.thr)
json.dump(thr, open(os.path.join(out, "thresholds.json"), "w")); print("thresholds (chosen on validation):", thr)
sp = pd.read_csv(os.path.join(cfg["work_dir"], "splits.csv"))
ids = sp[sp.split == a.split].case.tolist()
cases = list_cases(cfg)
margin = np.ceil(cfg["roi_margin_mm"] / np.asarray(cfg["spacing"])).astype(int)
rows, keep_vis = [], {}

for cid in ids:
    if a.deadline_min and (time.time() - T_START) / 60 > a.deadline_min:
        print(f"time limit reached: {len(set(r['case'] for r in rows))} of {len(ids)} test cases evaluated (the rest are left out)"); break
    f = cases.get(cid)
    if not f or not (f["ct"] and f["liver"] and f["tumor"]):
        print("skip (files missing):", cid); continue
    try:
        ct, liver_gt, tumor_gt = load_full_case(f, cfg)
    except Exception as e:
        print("skip", cid, e); continue
    rois = {}
    if liver_model is None or a.both_rois:
        rois["gt_liver"] = liver_gt
    if liver_model is not None:
        cc = load_coarse_ct(f, cfg)
        lp = predict_volume(liver_model, cc, cfg["liver_patch"], dev) > 0.5
        rois["pred_liver"] = upsample_nearest(largest_component(lp), ct.shape)
    for roi_name, liver in rois.items():
        liver_dice = dice(liver, liver_gt)
        if liver.sum() == 0:
            sl = tuple(slice(0, s) for s in ct.shape)
        else:
            sl = bbox(liver, margin, ct.shape)
        probs = {mn: predict_volume(m_, ct[sl], cfg["patch_size"], dev, tta=a.tta) for mn, m_ in models.items()}
        if "ens" in thr:
            probs["ens"] = np.mean([probs[mn] for mn in models], axis=0)
        for mname, prob in probs.items():
            full = np.zeros(ct.shape, dtype=np.uint8)
            full[sl] = postprocess_tumor(prob, liver[sl], thr[mname], cfg["min_component_voxels"])
            has = bool(tumor_gt.any())
            ls = lesion_stats(tumor_gt, full, cfg["spacing"], cfg["small_tumor_mm"], cfg["detect_iou"])
            rows.append(dict(model=mname, roi=roi_name, case=cid, has_tumor=has, liver_dice=liver_dice,
                             dice=dice(full, tumor_gt) if has else np.nan, iou=iou(full, tumor_gt) if has else np.nan,
                             hd95_mm=hd95(full, tumor_gt, cfg["spacing"]) if has else np.nan,
                             pred_voxels=int(full.sum()), **ls))
            if roi_name == list(rois)[-1] and has:
                z = int(np.argmax(tumor_gt.sum(axis=(0, 1))))
                keep_vis.setdefault(mname, []).append((cid, ct[:, :, z].copy(), tumor_gt[:, :, z].copy(), full[:, :, z].copy(), rows[-1]["dice"]))   # .copy(): a slice alone keeps the WHOLE scan in memory
    print("done", cid)
    if len({r["case"] for r in rows}) % 20 == 0:
        pd.DataFrame(rows).to_csv(os.path.join(out, "per_case_partial.csv"), index=False)   # a crash later still leaves results

if not rows:
    raise SystemExit("No test case could be evaluated (CT files missing, or the time limit was reached before the first case?). Check that the CTs of the test cases are on disk.")
df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "per_case.csv"), index=False)

def summarize(g):
    pos, neg = g[g.has_tumor], g[~g.has_tumor]
    sens = pos.n_det.sum() / max(pos.n_gt.sum(), 1)
    prec = pos.tp_pred.sum() / max(pos.tp_pred.sum() + g.fp.sum(), 1)
    return pd.Series(dict(
        n_scans=len(g), n_tumor_scans=len(pos),
        dice_mean=pos.dice.mean(), dice_std=pos.dice.std(), iou_mean=pos.iou.mean(), hd95_mean_mm=pos.hd95_mm.mean(),
        lesion_sensitivity=sens, lesion_precision=prec, lesion_f1=2 * sens * prec / max(sens + prec, 1e-9),
        small_sensitivity=pos.n_small_det.sum() / max(pos.n_small.sum(), 1), n_small=int(pos.n_small.sum()),
        large_sensitivity=pos.n_large_det.sum() / max(pos.n_large.sum(), 1), n_large=int(pos.n_large.sum()),
        sens_lt10mm=pos.n_lt10_det.sum() / max(pos.n_lt10.sum(), 1), n_lt10mm=int(pos.n_lt10.sum()),
        sens_10_20mm=pos.n_10_20_det.sum() / max(pos.n_10_20.sum(), 1), n_10_20mm=int(pos.n_10_20.sum()),
        sens_ge20mm=pos.n_ge20_det.sum() / max(pos.n_ge20.sum(), 1), n_ge20mm=int(pos.n_ge20.sum()),
        fp_per_scan=g.fp.mean(), neg_scan_fp_rate=float((neg.pred_voxels > 0).mean()) if len(neg) else np.nan,
        liver_dice_mean=g.liver_dice.mean()))
summ = pd.DataFrame({k: summarize(g) for k, g in df.groupby(["model", "roi"])}).T.round(4)
summ.index.names = ["model", "roi"]
summ.to_csv(os.path.join(out, "summary.csv")); print(summ.T.to_string())

if a.compare:
    A, B = a.compare; rng = np.random.default_rng(0); rb = []
    for roi in df.roi.unique():
        da = df[(df.model == A) & (df.roi == roi)].set_index("case"); db = df[(df.model == B) & (df.roi == roi)].set_index("case")
        common_ids = da.index.intersection(db.index)
        da, db = da.loc[common_ids], db.loc[common_ids]
        def stats(idx):
            x, y = da.iloc[idx], db.iloc[idx]
            ss = lambda d: d.n_small_det.sum() / max(d.n_small.sum(), 1)
            return dict(dice_diff=y.dice.mean() - x.dice.mean(), small_sens_diff=ss(y) - ss(x), fp_per_scan_diff=y.fp.mean() - x.fp.mean())
        point = stats(np.arange(len(da)))
        boots = pd.DataFrame([stats(rng.integers(0, len(da), len(da))) for _ in range(2000)])
        for k, v in point.items():
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            rb.append(dict(roi=roi, comparison=f"{B} minus {A}", metric=k, estimate=round(v, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4)))
    pd.DataFrame(rb).to_csv(os.path.join(out, "bootstrap.csv"), index=False); print(pd.DataFrame(rb).to_string())

for mname, items in keep_vis.items():
    items = sorted(items, key=lambda t: t[4]); pick = items[::max(1, len(items) // 8)][:8]
    if not pick: continue
    fig, ax = plt.subplots(len(pick), 3, figsize=(7.5, 2.5 * len(pick)), squeeze=False)
    for r, (cid, c, g, p, d) in enumerate(pick):
        for k, (img, title) in enumerate([(c, f"{cid} CT"), (g, "ground truth"), (p, f"prediction (Dice {d:.2f})")]):
            ax[r][k].imshow(np.rot90(img), cmap="gray"); ax[r][k].axis("off"); ax[r][k].set_title(title, fontsize=7)
        ax[r][1].imshow(np.rot90(c), cmap="gray"); ax[r][1].contour(np.rot90(g), levels=[0.5], colors="red", linewidths=0.8)
        ax[r][2].imshow(np.rot90(c), cmap="gray"); ax[r][2].contour(np.rot90(p), levels=[0.5], colors="yellow", linewidths=0.8)
    plt.tight_layout(); plt.savefig(os.path.join(figd, f"overlays_{mname}.png"), dpi=170); plt.close()
print("results in", out)
