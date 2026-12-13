"""
Preliminary EDA for the preprocessed liver subset. It reads the small meta.json files written by 04_preprocess.py
(original shape, spacing, HU statistics, tumor sizes), so no raw CT files are needed. Runs in about a minute.
Outputs go to <work_dir>/eda_out (CSV tables and PNG figures for the report).
"""
import glob, json, os, random
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_cfg, pre_dir, eq_diameter_mm
from lib_data import LIVER, TUMOR

cfg = load_cfg()
OUT = os.path.join(cfg["work_dir"], "eda_out"); os.makedirs(OUT, exist_ok=True)
fine = os.path.join(pre_dir(cfg), "fine")
rows, trows = [], []
for p in sorted(glob.glob(os.path.join(fine, "*_meta.json"))):
    cid = os.path.basename(p)[:-len("_meta.json")]; m = json.load(open(p))
    z = m["zooms"]
    rows.append(dict(case=cid, n_slices=m["orig_shape"][2], sx=z[0], sy=z[1], sz=z[2], hu_min=m["hu_min"], hu_max=m["hu_max"],
                     liver_volume_ml=m["liver_volume_ml"], liver_hu_mean=m["liver_hu_mean"], n_tumors=m["n_tumors"],
                     tumor_present=m["n_tumors"] > 0, tumor_hu_mean=m.get("tumor_hu_mean"),
                     tumor_fraction_of_liver=(sum(m["tumor_vol_ml"]) / m["liver_volume_ml"]) if m["n_tumors"] else 0.0))
    for v in m["tumor_vol_ml"]:
        trows.append(dict(case=cid, volume_ml=v, eq_diameter_mm=float((6 * v * 1000 / np.pi) ** (1 / 3))))
df, tdf = pd.DataFrame(rows), pd.DataFrame(trows)
df.to_csv(f"{OUT}/case_table.csv", index=False); tdf.to_csv(f"{OUT}/tumor_table.csv", index=False)
print(f"{len(df)} preprocessed cases | tumor present: {int(df.tumor_present.sum())} | tumors: {len(tdf)}")

df[["n_slices", "sx", "sy", "sz", "hu_min", "hu_max", "liver_volume_ml", "n_tumors"]].describe().T[["min", "25%", "50%", "75%", "max"]].to_csv(f"{OUT}/summary_stats.csv")
if len(tdf):
    tdf[["volume_ml", "eq_diameter_mm"]].describe().T[["min", "25%", "50%", "75%", "max"]].to_csv(f"{OUT}/tumor_size_stats.csv")
    bins = pd.cut(tdf.eq_diameter_mm, [0, 10, 20, 1e9], labels=["<10 mm", "10-20 mm", ">=20 mm"]).value_counts().reindex(["<10 mm", "10-20 mm", ">=20 mm"])
    bins.to_csv(f"{OUT}/tumor_size_bins.csv"); print(bins.to_string())
iss = {}
ip = os.path.join(cfg["work_dir"], "preprocess_issues.csv")
if os.path.exists(ip) and os.path.getsize(ip) > 5:
    for k, v in pd.read_csv(ip)["issue"].str.split(" ").str[0:2].str.join(" ").value_counts().items(): iss[f"removed: {k}"] = int(v)
mp = os.path.join(cfg["work_dir"], "manifest.csv")
if os.path.exists(mp):
    mf = pd.read_csv(mp)
    iss["cases scanned (masks)"] = len(mf); iss["missing liver or tumor mask file"] = int((~mf.usable.astype(bool)).sum())
pd.Series(iss, name="count").to_csv(f"{OUT}/issue_log_counts.csv"); print(pd.Series(iss).to_string())

tp = int(df.tumor_present.sum())
plt.figure(figsize=(4, 3)); plt.bar(["tumor present", "tumor absent"], [tp, len(df) - tp]); plt.ylabel("scans"); plt.title("Class balance")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_class_balance.png", dpi=200); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for a, c in zip(ax, ["sx", "sy", "sz"]): a.hist(df[c].dropna(), bins=20); a.set_title(f"voxel spacing {c[1]} (mm)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_spacing.png", dpi=200); plt.close()
if len(tdf):
    plt.figure(figsize=(5, 3)); plt.hist(np.log10(tdf.volume_ml.clip(lower=1e-3)), bins=25)
    plt.xlabel("log10 tumor volume (mL)"); plt.ylabel("tumors"); plt.tight_layout(); plt.savefig(f"{OUT}/fig3_tumor_volume.png", dpi=200); plt.close()
    print("tumors under 20 mm equivalent diameter:", int((tdf.eq_diameter_mm < 20).sum()), "of", len(tdf))
d2 = df.dropna(subset=["tumor_hu_mean"])
if len(d2):
    plt.figure(figsize=(4, 3)); plt.hist([df.liver_hu_mean, d2.tumor_hu_mean], bins=20, label=["liver", "tumor"])
    plt.xlabel("mean HU per scan"); plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig5_hu_liver_vs_tumor.png", dpi=200); plt.close()
random.seed(42)
pos = df[df.tumor_present].case.tolist(); pick = random.sample(pos, min(12, len(pos)))
if pick:
    cols = 4; rws = int(np.ceil(len(pick) / cols))
    fig, ax = plt.subplots(rws, cols, figsize=(3 * cols, 3 * rws), squeeze=False)
    for a in ax.ravel(): a.axis("off")
    for a, cid in zip(ax.ravel(), pick):
        ct = np.load(os.path.join(fine, f"{cid}_ct.npy"), mmap_mode="r"); lab = np.load(os.path.join(fine, f"{cid}_lab.npy"), mmap_mode="r")
        s = int(np.argmax(((np.asarray(lab) & TUMOR) > 0).sum(axis=(0, 1))))
        a.imshow(np.rot90(np.asarray(ct[:, :, s])), cmap="gray")
        a.contour(np.rot90((np.asarray(lab[:, :, s]) & LIVER) > 0), levels=[0.5], colors="cyan", linewidths=0.6)
        a.contour(np.rot90((np.asarray(lab[:, :, s]) & TUMOR) > 0), levels=[0.5], colors="red", linewidths=0.8); a.set_title(cid, fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig4_overlays.png", dpi=200); plt.close()
print("done, see", OUT)
