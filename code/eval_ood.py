"""Evaluate trained linear models (no retraining) on in-distribution and OOD test sets.

python eval_ood.py --runs runs/pifno_full runs/st2d_full runs/deeponet_full runs/unet_full --out runs/ood
"""
import argparse, glob, json, os
import numpy as np
import torch
from config import Config
from train import load
from train_st import staged_metrics


def loader(run):
    ck = torch.load(f"{run}/model.pt", map_location="cpu")
    if ck.get("arch") in ("deeponet", "unet"):
        from baselines import load_baseline
        return load_baseline(f"{run}/model.pt")
    from fno3d import load_surrogate
    return load_surrogate(f"{run}/model.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--ood_dir", default="data/ood")
    ap.add_argument("--out", default="runs/ood")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cfg = Config()
    sets = {"in_distribution": a.data, **{os.path.basename(p)[:-4]: p for p in sorted(glob.glob(f"{a.ood_dir}/*.npz"))}}
    res = {}
    for run in a.runs:
        if not os.path.exists(f"{run}/model.pt"):
            print("skip (missing)", run); continue
        pred = loader(run); name = os.path.relpath(run, "runs"); res[name] = {}
        for sname, path in sets.items():
            with torch.no_grad():
                m = staged_metrics(cfg, pred, load(path, "test"))
            res[name][sname] = m
            print(f"{name:16s} {sname:16s} relL2 {m['rel_l2_mean']:.4f} settle MAE {m['settle_all_mae_mm']:.1f} mm rebound {m['rebound_frac']:.3f}", flush=True)
    path = f"{a.out}/ood_metrics.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)                                   # merge: several eval passes write the same file
    json.dump(old, open(path, "w"), indent=1)
