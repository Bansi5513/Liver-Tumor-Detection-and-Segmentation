"""Step 6. Train the liver ROI model on coarse whole-body volumes.
Its predicted liver mask defines the ROI for end-to-end testing (so results are not helped by perfect ROIs).
  python 06_train_liver.py --minutes 30      (or --epochs N)
Checkpoint: work/ckpt/liver.pt"""
import argparse, math, os, time, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from common import load_cfg, ensure, pre_dir
from lib_model import build_model, dice_bce_loss, predict_volume
from lib_data import LiverPatchDataset, load_coarse
from lib_metrics import dice

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--minutes", type=float, default=None); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); cfg = load_cfg()
torch.manual_seed(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pre = pre_dir(cfg)
sp = pd.read_csv(os.path.join(cfg["work_dir"], "splits.csv"))
have = lambda c: os.path.exists(os.path.join(pre, "coarse", f"{c}_ct.npy"))
tr = [c for c in sp[sp.split == "train"].case if have(c)]; va = [c for c in sp[sp.split == "val"].case if have(c)]
print(f"liver model | device {dev} | train {len(tr)} val {len(va)}")
model = build_model("unet", prior_bias=0.0, channels=cfg.get("liver_channels")).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
use_amp = dev.type == "cuda"; scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)
iters = cfg["iters_per_epoch"]; state = dict(epochs=a.epochs, step=0, fixed=a.minutes is None)
lr_at = lambda s: cfg["lr"] * min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s / max(state["epochs"] * iters, 1), 1.0)))
ds = LiverPatchDataset(tr, pre, cfg["liver_patch"], iters * cfg["batch_size"], a.seed)
ensure(os.path.join(cfg["work_dir"], "ckpt")); ck = os.path.join(cfg["work_dir"], "ckpt", "liver.pt")
best, bad, ep = -1, 0, 0
while ep < state["epochs"]:
    ep += 1; ds.set_epoch(ep); model.train(); run = 0.0; t0 = time.time()
    dl = DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    for x, y in dl:
        for g in opt.param_groups: g["lr"] = lr_at(state["step"])
        x, y = x.to(dev), y.to(dev); opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, enabled=use_amp):
            logits = model(x)
        loss = dice_bce_loss(logits.float(), y)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(opt); scaler.update(); state["step"] += 1; run += loss.item()
    sec = time.time() - t0
    if not state["fixed"]:        # choose the number of epochs from the measured speed
        state["epochs"] = max(10, int(a.minutes * 60 / (sec * 1.1))); state["fixed"] = True
        print(f"measured {sec:.0f} s/epoch -> training for {state['epochs']} epochs (about {a.minutes:.0f} min)")
    if ep % cfg["val_every"] == 0 or ep == state["epochs"]:
        ds_ = [dice(predict_volume(model, np.asarray(load_coarse(pre, c)["ct"], dtype=np.float32), cfg["liver_patch"], dev, overlap=0.25) > 0.5,
                    np.asarray(load_coarse(pre, c)["liver"])) for c in va]
        score = float(np.mean(ds_)) if ds_ else 0.0
        print(f"ep {ep}/{state['epochs']} loss {run/len(dl):.4f} val liver dice {score:.3f} ({sec:.0f}s)", flush=True)
        if score > best:
            best, bad = score, 0; torch.save(dict(model=model.state_dict(), arch="unet", channels=cfg.get("liver_channels"), score=score), ck)
        else:
            bad += 1
        if bad >= cfg["patience"]: break
    else:
        print(f"ep {ep}/{state['epochs']} loss {run/len(dl):.4f} ({sec:.0f}s)", flush=True)
print("best liver val dice", best, "->", ck)
