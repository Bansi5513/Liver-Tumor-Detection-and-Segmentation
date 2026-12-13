"""Step 3. Patient-level train/val/test split, stratified by tumor group, fixed seed.
Groups: neg (no tumor), small (has at least one small tumor), large (tumors, none small).
Output: work/splits.csv  (case, group, split). One shared split for every model."""
import os, pandas as pd
from sklearn.model_selection import train_test_split
from common import load_cfg

cfg = load_cfg()
m = pd.read_csv(os.path.join(cfg["work_dir"], "manifest.csv"))
chosen = [l.strip() for l in open(os.path.join(cfg["work_dir"], "chosen_cases.txt")) if l.strip()]
m = m[m["case"].isin(chosen)].copy()
m["group"] = "neg"
m.loc[m["tumor_present"] == True, "group"] = "large"
m.loc[(m["tumor_present"] == True) & (m["n_small"] > 0), "group"] = "small"
sp = cfg["split"]
def strat(y):  # stratify only if every group has at least 2 members
    return y if y.value_counts().min() >= 2 else None
train, rest = train_test_split(m, test_size=1 - sp["train"], random_state=cfg["seed"], stratify=strat(m["group"]))
val, test = train_test_split(rest, test_size=sp["test"] / (sp["val"] + sp["test"]), random_state=cfg["seed"], stratify=strat(rest["group"]))
out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])[["case", "group", "split"]]
out.to_csv(os.path.join(cfg["work_dir"], "splits.csv"), index=False)
print(out.groupby(["split", "group"]).size().unstack(fill_value=0))
