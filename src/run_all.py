"""Runs the WHOLE project with one command. Safe to stop and start again: finished steps are skipped and training resumes.
It is time-aware: give it the hours you have and it splits the time between the models and the final evaluation.

  python run_all.py --repo AbdomenAtlas/AbdomenAtlas3.0Mini --chunks 12 --hours 8

Steps: mask download -> pick cases -> split -> (per data chunk: download CTs, preprocess, delete raw CTs) -> EDA ->
       liver ROI model -> tumor models (M0 baseline, M3 proposed, optional M1/M2) -> test evaluation -> results zip."""
import argparse, glob, json, os, shutil, subprocess, sys, time, zipfile
import torch
from common import load_cfg, ensure, pre_dir

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="AbdomenAtlas/AbdomenAtlas3.0Mini")
ap.add_argument("--chunks", type=int, default=12, help="data chunks of about 232 patients each (about 14 GB download per chunk)")
ap.add_argument("--hours", type=float, default=8.0, help="total time you can use in this run (leave a safety margin below the platform limit)")
ap.add_argument("--models", nargs="+", default=["m0", "m3"])
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--liver-minutes", type=float, default=None)
ap.add_argument("--model-minutes", type=float, default=None, help="minutes per tumor model (default: split the remaining time)")
ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
ap.add_argument("--tta", action="store_true")
ap.add_argument("--max-prep-hours", type=float, default=4.5, help="stop adding data chunks after this much time and use what is ready")
ap.add_argument("--min-free-gb", type=float, default=32.0, help="stop adding data chunks when the free scratch disk falls below this")
ap.add_argument("--allow-cpu", action="store_true")
a = ap.parse_args()
t0 = time.time(); cfg = load_cfg(); py = sys.executable
if not torch.cuda.is_available() and not a.allow_cpu:
    sys.exit("No GPU found. Training on a CPU would take days. Choose a GPU runtime (or pass --allow-cpu for a tiny test).")
done_dir = ensure(os.path.join(cfg["work_dir"], "done"))
flag = lambda n: os.path.join(done_dir, n + ".flag")
elapsed_min = lambda: (time.time() - t0) / 60

def step(name, cmd, fatal=True):
    if os.path.exists(flag(name)):
        print(f"[skip] {name} (already done)"); return
    print(f"\n=== {name}  (elapsed {elapsed_min():.0f} min) ===\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        if not fatal:
            print(f"\nStep '{name}' failed (exit code {r.returncode}). Continuing so that the results zip is still made.", flush=True); return
        sys.exit(f"Step '{name}' failed (exit code {r.returncode}). Fix the problem and run the same command again; finished steps are skipped.")
    open(flag(name), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))

step("1_masks", [py, "01_download_subset.py", "--repo", a.repo, "--masks", str(a.chunks)])
step("2_manifest", [py, "02_build_manifest.py"])
step("3_splits", [py, "03_make_splits.py"])
plan = json.load(open(os.path.join(cfg["work_dir"], "archive_plan.json")))["image_archives"]
n_chunks_ready = 0
for k in range(len(plan)):
    if k > 0 and not os.path.exists(flag(f"4_chunk{k}_preprocess")):
        free_gb = shutil.disk_usage(cfg.get("scratch_dir", cfg["work_dir"])).free / 1e9
        if free_gb < a.min_free_gb or elapsed_min() > a.max_prep_hours * 60:
            print(f"\n[stop adding data] before chunk {k}: free disk {free_gb:.0f} GB, elapsed {elapsed_min():.0f} min "
                  f"-> continuing with the {n_chunks_ready} chunks that are ready (cases of later chunks are simply not used).", flush=True)
            break
    step(f"4_chunk{k}_images", [py, "01_download_subset.py", "--repo", a.repo, "--images", "--only", str(k)])
    step(f"4_chunk{k}_preprocess", [py, "04_preprocess.py", "--delete-raw", "--workers", str(a.workers)])
    n_chunks_ready += 1
    if k == 0:    # 2-minute self-test of the real training code on the first chunk: a bug shows up now, not after hours
        step("4b_selftest", [py, "05_train_tumor.py", "--model", "m3", "--seed", "99", "--epochs", "2"])
        for f_ in glob.glob(os.path.join(cfg["work_dir"], "ckpt", "m3_s99*")) + glob.glob(os.path.join(cfg["work_dir"], "logs", "m3_s99*")): os.remove(f_)
step("5_eda", [py, "eda_liver.py"])

remaining = max(a.hours * 60 - elapsed_min(), 30)
eval_min = max(45, 0.20 * remaining)
pool = remaining - eval_min
runs = [(m, s) for m in a.models for s in range(a.seeds)]
liver_min = a.liver_minutes or min(60, 0.12 * pool)
model_min = a.model_minutes or max(15, (pool - liver_min) / len(runs))
print(f"\nTime plan: {remaining:.0f} min left | liver model {liver_min:.0f} min | each tumor model {model_min:.0f} min x {len(runs)} | evaluation reserve {eval_min:.0f} min")
step("6_liver", [py, "06_train_liver.py", "--minutes", f"{liver_min:.1f}"])
first_for_seed = {}
for m, s in runs:
    cmd = [py, "05_train_tumor.py", "--model", m, "--seed", str(s), "--resume"]
    if s in first_for_seed:     # same number of epochs for every model of a seed: a fair comparison
        cmd += ["--epochs-from", os.path.join(cfg["work_dir"], "ckpt", f"{first_for_seed[s]}_s{s}_last.pt")]
    else:
        first_for_seed[s] = m; cmd += ["--minutes", f"{model_min:.1f}"]
    step(f"7_train_{m}_s{s}", cmd)
names = [f"{m}_s{s}" for m, s in runs]
cmd = [py, "07_evaluate.py", "--models"] + names + ["--liver-ckpt", os.path.join(cfg["work_dir"], "ckpt", "liver.pt")]
if len(a.models) >= 2: cmd += ["--compare", f"{a.models[0]}_s0", f"{a.models[1]}_s0"]
if a.tta: cmd += ["--tta"]
if len(names) >= 2: cmd += ["--ensemble"]
cmd += ["--deadline-min", f"{max(15.0, a.hours * 60 - elapsed_min() - 15):.0f}"]      # never run into the session limit
step("8_evaluate", cmd, fatal=False)

# ---- bundle the small result files into one zip ----
out_zip = os.path.join(cfg.get("bundle_dir", cfg["work_dir"]), "results_bundle.zip")
ensure(os.path.dirname(out_zip))
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ["results", "eda_out", "logs"]:
        for p in glob.glob(os.path.join(cfg["work_dir"], folder, "**", "*"), recursive=True):
            if os.path.isfile(p): z.write(p, os.path.relpath(p, cfg["work_dir"]))
    for p in glob.glob(os.path.join(cfg["work_dir"], "ckpt", "*.pt")):
        if not p.endswith("_last.pt"): z.write(p, os.path.relpath(p, cfg["work_dir"]))
    for n in ["manifest.csv", "splits.csv", "chosen_cases.txt", "preprocess_issues.csv", "archive_plan.json"]:
        p = os.path.join(cfg["work_dir"], n)
        if os.path.exists(p): z.write(p, n)
if not os.path.exists(flag("8_evaluate")):
    print("\nNOTE: the evaluation did not finish. The zip holds the models, logs and any partial results (results/per_case_partial.csv). Run this cell again to retry the evaluation only.")
print(f"\nALL DONE in {elapsed_min()/60:.1f} h. Results: {out_zip}")
