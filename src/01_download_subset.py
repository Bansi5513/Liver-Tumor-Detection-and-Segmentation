"""Step 1. Download only what you need from AbdomenAtlas 3.0 Mini (Hugging Face).
The data is stored as big tar.gz archives (about 232 cases and 14 GB per image archive), so cases cannot be
downloaded one by one. This script downloads ONE archive at a time, keeps only the files we need, and deletes the archive.

  python 01_download_subset.py --repo AbdomenAtlas/AbdomenAtlas3.0Mini --list
  python 01_download_subset.py --repo AbdomenAtlas/AbdomenAtlas3.0Mini --masks 4     # liver + tumor masks for 4 spread-out chunks of cases
  python 02_build_manifest.py                                                         # finds liver-tumor cases and picks the pilot subset
  python 01_download_subset.py --repo AbdomenAtlas/AbdomenAtlas3.0Mini --images      # CT scans of the chosen cases only
"""
import argparse, json, os
from huggingface_hub import HfApi, hf_hub_download
from common import load_cfg, ensure, tmp_dir
from lib_download import archive_range, overlaps, pick_evenly, extract_wanted, mask_keep_fn, image_keep_fn

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--list", action="store_true")
ap.add_argument("--masks", type=int, default=None, help="number of image-archive chunks to use (each about 232 cases)")
ap.add_argument("--images", action="store_true")
ap.add_argument("--only", type=int, nargs="*", default=None, help="with --images: only these chunk numbers of the plan (0-based)")
a = ap.parse_args()
cfg = load_cfg(); ensure(cfg["work_dir"])
plan_path = os.path.join(cfg["work_dir"], "archive_plan.json")
tmp = ensure(tmp_dir(cfg))

files = HfApi().list_repo_files(a.repo, repo_type="dataset")
img_arcs = sorted(f for f in files if f.startswith("image_only/") and f.endswith(".tar.gz"))
mask_arcs = sorted(f for f in files if f.startswith("mask_only/") and f.endswith(".tar.gz"))
mask_loose = [f for f in files if f.startswith("mask_only/") and not f.endswith(".tar.gz")]

def fetch(fn):
    return hf_hub_download(a.repo, fn, repo_type="dataset", local_dir=tmp)

if a.list:
    open(os.path.join(cfg["work_dir"], "file_list.txt"), "w").write("\n".join(files))
    print(f"{len(files)} files in repo | image archives: {len(img_arcs)} | mask archives: {len(mask_arcs)} | loose mask files: {len(mask_loose)}")
    print("\n".join(files[:40]))

elif a.masks:
    chosen = pick_evenly(img_arcs, a.masks)
    ranges = [archive_range(f) for f in chosen]
    print("image chunks chosen:", [os.path.basename(c) for c in chosen])
    json.dump(dict(image_archives=[dict(file=f, range=r) for f, r in zip(chosen, ranges)]), open(plan_path, "w"), indent=1)
    wanted = {os.path.basename(p) for p in cfg["liver_patterns"] + cfg["tumor_patterns"]}
    use = [m for m in mask_arcs if any(overlaps(archive_range(m), r) for r in ranges)]
    print("mask archives to read:", len(use))
    for m in use:
        print("downloading", m, flush=True)
        p = fetch(m)
        n, seen = extract_wanted(p, mask_keep_fn(wanted), cfg["raw_root"])
        os.remove(p)
        print(f"   kept {n} mask files. Most common file names in this archive: {seen.most_common(8)}")
    if not use and mask_loose:
        from huggingface_hub import snapshot_download
        pats = [f"mask_only/BDMAP_{i:08d}/segmentations/{b}" for (lo, hi) in ranges for i in range(lo, hi + 1) for b in wanted]
        snapshot_download(a.repo, repo_type="dataset", local_dir=cfg["raw_root"], allow_patterns=pats)
    if not use and not mask_loose:
        print("No mask files found in the repo listing. Send the output of --list to get help.")

elif a.images:
    plan = json.load(open(plan_path))
    chosen = [l.strip() for l in open(os.path.join(cfg["work_dir"], "chosen_cases.txt")) if l.strip()]
    for k, item in enumerate(plan["image_archives"]):
        if a.only is not None and k not in a.only:
            continue
        r = item["range"]
        mine = [c for c in chosen if r and r[0] <= int(c.split("_")[-1].lstrip("A") or 0) <= r[1]]
        if not mine:
            continue
        print("downloading", item["file"], f"(keeping {len(mine)} CTs)", flush=True)
        p = fetch(item["file"])
        n, _ = extract_wanted(p, image_keep_fn(mine), cfg["raw_root"])
        os.remove(p)
        print(f"   kept {n} CT files")
    print("done. CT files are in", cfg["raw_root"])
