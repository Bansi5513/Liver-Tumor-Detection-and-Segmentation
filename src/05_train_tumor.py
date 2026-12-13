"""Step 5. Train a liver-tumor model (works on liver-cropped, preprocessed patches).

  python 05_train_tumor.py --model m0 --seed 0 --minutes 90    # baseline: 3D U-Net, Dice+BCE, standard foreground oversampling (33%)
  python 05_train_tumor.py --model m3 --seed 0 --minutes 90    # proposed: small-tumor oversampling + Focal Tversky + BCE
  (m1 = m0 + small-tumor oversampling only, m2 = m0 + new loss only, m4 = m3 + attention gates)

--minutes sets a time budget: the number of epochs is chosen from the measured speed, so the learning-rate
schedule always finishes on time. Re-run the same command with --resume after a disconnect.
Checkpoint: work/ckpt/<model>_s<seed>.pt (best on validation)   Log: work/logs/<model>_s<seed>.csv"""
import argparse, math, os, time, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from common import load_cfg, ensure, pre_dir
from lib_model import build_model, dice_bce_loss, focal_tversky_bce_loss, predict_volume, postprocess_tumor
from lib_data import TumorPatchDataset, load_fine, decode_full
from lib_metrics import dice

VARIANTS = {
    "m0": dict(loss="dice_bce", pos_ratio=0.33, small_ratio=0.0, arch="unet"),   # nnU-Net-style baseline sampling
    "m1": dict(loss="dice_bce", pos_ratio=0.50, small_ratio=0.5, arch="unet"),   # + small-tumor oversampling
    "m2": dict(loss="ft_bce",   pos_ratio=0.33, small_ratio=0.0, arch="unet"),   # + Focal Tversky + BCE
    "m3": dict(loss="ft_bce",   pos_ratio=0.50, small_ratio=0.5, arch="unet"),   # proposed
    "m4": dict(loss="ft_bce",   pos_ratio=0.50, small_ratio=0.5, arch="attention"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=VARIANTS)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--minutes", type=float, default=None, help="time budget for training (overrides --epochs)")
ap.add_argument("--epochs-from", default=None, help="use the same total number of epochs as another run (path to its *_last.pt), for a fair comparison")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
cfg = load_cfg(); v = VARIANTS[a.model]
if a.epochs_from:
    a.epochs = torch.load(a.epochs_from, map_location="cpu", weights_only=False)["total_epochs"]
    print("using the same number of epochs as", a.epochs_from, "->", a.epochs)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pre = pre_dir(cfg)
sp = pd.read_csv(os.path.join(cfg["work_dir"], "splits.csv"))
have = lambda c: os.path.exists(os.path.join(pre, "fine", f"{c}_lab.npy"))
tr = [c for c in sp[sp.split == "train"].case if have(c)]
va = [c for c in sp[sp.split == "val"].case if have(c)]
print(f"{a.model} seed {a.seed} | device {dev} | train {len(tr)} val {len(va)}")

model = build_model(v["arch"], channels=cfg.get("channels")).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
use_amp = dev.type == "cuda"
scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)
ft = cfg["focal_tversky"]
loss_fn = (lambda x, y: focal_tversky_bce_loss(x, y, ft["alpha"], ft["beta"], ft["gamma"], cfg.get("bce_weight", 1.0))) \
    if v["loss"] == "ft_bce" else dice_bce_loss
iters, warm = cfg["iters_per_epoch"], cfg.get("warmup_iters", 300)
state = dict(epochs=a.epochs or cfg["max_epochs"], step=0, lr_mult=1.0)

def lr_at(step):   # linear warm-up, then cosine decay to zero at the last iteration
    total = max(state["epochs"] * iters, 1)
    return cfg["lr"] * state["lr_mult"] * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0)))

ds = TumorPatchDataset(tr, pre, cfg["patch_size"], iters * cfg["batch_size"], True,
                       v["pos_ratio"], v["small_ratio"], seed=a.seed)

def validate():
    dices, neg_fp = [], []
    for c in va:
        d = decode_full(load_fine(pre, c))
        prob = predict_volume(model, d["ct"], cfg["patch_size"], dev, overlap=0.25)
        pred = postprocess_tumor(prob, d["liver"], 0.5, cfg["min_component_voxels"])
        gt = d["tumor"]
        if gt.any(): dices.append(dice(pred, gt))
        else: neg_fp.append(float(pred.any()))
    dpos = float(np.mean(dices)) if dices else 0.0
    fpr = float(np.mean(neg_fp)) if neg_fp else 0.0
    return dpos, fpr, dpos - 0.05 * fpr

ensure(os.path.join(cfg["work_dir"], "ckpt")); ensure(os.path.join(cfg["work_dir"], "logs"))
ck = os.path.join(cfg["work_dir"], "ckpt", f"{a.model}_s{a.seed}.pt")            # the checkpoint used for evaluation
ck_best = os.path.join(cfg["work_dir"], "ckpt", f"{a.model}_s{a.seed}_bestval.pt")
last = os.path.join(cfg["work_dir"], "ckpt", f"{a.model}_s{a.seed}_last.pt")
log, best, bad, ep, elapsed = [], -1.0, 0, 0, 0.0
if a.resume and os.path.exists(last):
    st = torch.load(last, map_location=dev, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    log, best, bad, ep = st["log"], st["best"], st["bad"], st["epoch"]
    state.update(epochs=st["total_epochs"], step=st["step"]); elapsed = st.get("elapsed", 0.0)
    print("resumed from epoch", ep, "of", state["epochs"])
budget_fixed = a.minutes is None or (a.resume and ep > 0)
n_skipped, n_restore = 0, 0

while ep < state["epochs"]:
    ep += 1; ds.set_epoch(ep); model.train(); t0 = time.time(); run = 0.0
    dl = DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"], shuffle=False)
    for x, y in dl:
        for g in opt.param_groups: g["lr"] = lr_at(state["step"])
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        if not torch.isfinite(loss):       # rare fp16 overflow: skip this batch instead of damaging the weights
            n_skipped += 1; state["step"] += 1; continue
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(opt); scaler.update(); state["step"] += 1; run += loss.item()
    if n_skipped:
        print(f"   epoch {ep}: skipped {n_skipped} batches with a non-finite loss", flush=True); n_skipped = 0
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        n_restore += 1
        print(f"WARNING epoch {ep}: the weights became NaN/inf (restore {n_restore}; it gives up after 3). Going back to the last good epoch with half the learning rate.", flush=True)
        if n_restore > 3 or not os.path.exists(last):
            print("Too many failures: stopping this training. The best validation checkpoint will be used.", flush=True); break
        st = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); state["step"] = st["step"]
        state["lr_mult"] *= 0.5; ep = st["epoch"]
        continue
    row = dict(epoch=ep, train_loss=run / max(len(dl), 1), sec=round(time.time() - t0, 1), lr=lr_at(state["step"]))
    if ep % cfg["val_every"] == 0 or ep == state["epochs"]:
        tv = time.time(); dpos, fpr, score = validate(); vsec = time.time() - tv
        row.update(val_dice_pos=dpos, val_neg_fp_rate=fpr, val_score=score)
        if not budget_fixed:      # fix the total number of epochs once, after the first validation, from real timings
            per_epoch = row["sec"] + vsec / cfg["val_every"]
            state["epochs"] = max(ep + 5, int(a.minutes * 60 / per_epoch)); budget_fixed = True
            print(f"measured {per_epoch:.0f} s/epoch -> training for {state['epochs']} epochs (about {a.minutes:.0f} min)")
        if score > best:
            best, bad = score, 0
            torch.save(dict(model=model.state_dict(), arch=v["arch"], channels=cfg.get("channels"), cfg=cfg, epoch=ep, score=score), ck_best)
        else:
            bad += 1
        print(f"ep {ep}/{state['epochs']} loss {row['train_loss']:.4f} val dice {dpos:.3f} neg-FP {fpr:.2f} best {best:.3f} ({row['sec']:.0f}s train, {vsec:.0f}s val)", flush=True)
    else:
        print(f"ep {ep}/{state['epochs']} loss {row['train_loss']:.4f} ({row['sec']:.0f}s)", flush=True)
    log.append(row)
    if not budget_fixed and ep == 1 and a.minutes:      # provisional length until the first validation
        state["epochs"] = max(cfg["val_every"] + 1, int(a.minutes * 60 / (row["sec"] * 1.15)))
    elapsed += time.time() - t0
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, log=log, best=best, bad=bad,
                    step=state["step"], total_epochs=state["epochs"], elapsed=elapsed), last)
    pd.DataFrame(log).to_csv(os.path.join(cfg["work_dir"], "logs", f"{a.model}_s{a.seed}.csv"), index=False)
    if bad >= cfg["patience"]:
        print("early stopping"); break
import shutil
final_ok = all(torch.isfinite(p).all().item() for p in model.parameters())
if not final_ok: print("WARNING: the final weights are not finite, the best validation checkpoint is used instead", flush=True)
if cfg.get("select", "final") == "final" and final_ok:
    torch.save(dict(model=model.state_dict(), arch=v["arch"], channels=cfg.get("channels"), cfg=cfg, epoch=ep, score=None), ck)
    print("final weights (epoch", ep, ") ->", ck, "| best validation score was", round(best, 4), "(kept in", ck_best + ")")
else:
    shutil.copy(ck_best, ck); print("best validation checkpoint ->", ck, "| score", round(best, 4))
