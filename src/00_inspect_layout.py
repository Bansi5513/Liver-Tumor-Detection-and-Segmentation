"""Step 0. Look at what you downloaded and check the file patterns in config.yaml.
Run:  python 00_inspect_layout.py
It prints the first folders, every file name it sees, and how many cases match the CT / liver / tumor patterns."""
import glob, os, collections
from common import load_cfg, list_cases

cfg = load_cfg()
root = cfg["raw_root"]
print("raw_root:", os.path.abspath(root))
names = collections.Counter()
for p in glob.glob(os.path.join(root, "**", "*.nii.gz"), recursive=True):
    names[os.path.relpath(p, root).split(os.sep, 1)[-1] if os.sep in os.path.relpath(p, root) else p] += 1
print("\nMost common file paths (relative to a case folder):")
for n, c in names.most_common(40):
    print(f"  {c:6d}  {n}")
cases = list_cases(cfg)
print(f"\nCase folders found: {len(cases)}")
for k in ("ct", "liver", "tumor"):
    print(f"  with {k:6s}: {sum(v[k] is not None for v in cases.values())}")
print("\nIf liver or tumor counts are 0, edit liver_patterns / tumor_patterns in config.yaml "
      "using the file names printed above.")
