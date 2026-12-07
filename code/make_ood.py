"""Out-of-distribution TEST sets (no training data): parameters outside the training ranges in config.py.

python make_ood.py --n 200 --workers 8 --out data/ood
Writes data/ood/<name>.npz with test_* keys only (same format as make_dataset.py).
  spacing   : drain spacing 3.0-4.0 m      (train 1.5-3.0 m)
  load      : total load 100-140 kPa       (train 40-100 kPa)
  thetav075 : vertical scale of fluctuation 0.75 m (train 1.5 m)
  thetav3   : vertical scale of fluctuation 3.0 m  (train 1.5 m)
The reference solver is unchanged; only the sampled inputs differ.
"""
import argparse, os, dataclasses
import numpy as np
from config import Config
from fields import KLField
from make_dataset import generate

VARIANTS = dict(spacing=dict(drain_spacing_range=(3.0, 4.0)), load=dict(q_total_range=(100.0, 140.0)),
                thetav075=dict(theta_v=0.75), thetav3=dict(theta_v=3.0))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/ood")
    ap.add_argument("--only", default="", help="comma list of variants")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for i, (name, kw) in enumerate(VARIANTS.items()):
        if a.only and name not in a.only.split(","):
            continue
        cfg = dataclasses.replace(Config(), **kw); kl = KLField(cfg)
        te = generate(cfg, kl, a.n, 100 + i, a.workers)
        np.savez_compressed(f"{a.out}/{name}.npz", **{f"test_{k}": v for k, v in te.items()})
        print(f"{name}: {kw}, KL energy {kl.energy:.2f}, saved {a.out}/{name}.npz")
