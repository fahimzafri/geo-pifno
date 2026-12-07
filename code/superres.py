"""Zero-shot super-resolution: query a model trained on 64x32 on a 128x64 grid (no retraining).

The KL basis is recomputed on the fine grid. Drains and smear zones keep the SAME physical width as on
the training grid (2 fine cells = 1 coarse cell), so only the resolution changes, not the problem.
Reference = the same finite-volume solver on the fine grid. Reported for context:
  * operator on fine inputs          vs fine solver   (zero-shot super-resolution)
  * operator on coarse inputs, upsampled vs fine solver
  * coarse solver, upsampled         vs fine solver   (discretisation floor of the coarse grid)

python superres.py --model runs/st2d_full/model.pt --n 50 --out runs/superres
"""
import argparse, json, os, dataclasses, time
import numpy as np
import torch
from config import Config
from fields import KLField, staged_load
from solver import solve
from fno3d import load_surrogate


def layout(cfg, spacing, depth_frac, f):
    """Drain/smear masks with drain width = f cells and smear width = f cells each side."""
    X, Z = cfg.grid()
    drain = np.zeros((cfg.nz, cfg.nx), bool)
    xs = np.arange(spacing / 2.0, cfg.width, spacing)
    coarse_dx = cfg.dx * f
    c0 = np.clip(np.round(xs / coarse_dx - 0.5).astype(int), 0, cfg.nx // f - 1)   # coarse column index
    rows = Z[:, 0] <= depth_frac * cfg.depth
    for c in np.unique(c0):
        drain[rows, c * f:(c + 1) * f] = True
    smear = np.zeros_like(drain)
    for s in range(1, f + 1):
        smear[:, s:] |= drain[:, :-s]; smear[:, :-s] |= drain[:, s:]
    return drain, smear & ~drain


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/st2d_full/model.pt")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="runs/superres")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cc = Config(); cf = dataclasses.replace(Config(), nx=2 * cc.nx, nz=2 * cc.nz)
    t0 = time.time(); klf = KLField(cf); print(f"fine KL: energy {klf.energy:.2f} ({time.time()-t0:.0f}s)", flush=True)
    pred = load_surrogate(a.model); rng = np.random.default_rng(77)
    R = dict(op_fine=[], op_coarse_up=[], solver_coarse_up=[], t_fine_solver=[], t_coarse_solver=[])
    up = lambda x: np.repeat(np.repeat(x, 2, -2), 2, -1)
    for i in range(a.n):
        xi = klf.sample_xi(rng); sp = rng.uniform(*cc.drain_spacing_range); df = rng.uniform(*cc.drain_depth_frac_range)
        sr = rng.uniform(*cc.smear_ratio_range); q = staged_load(cc, rng)
        lk_f = klf.log_k(xi); dr_f, sm_f = layout(cf, sp, df, 2); lke_f = lk_f + np.log(sr) * sm_f
        # coarse version of the same site: block-average ln k, standard coarse drain layout
        lk_c = lk_f.reshape(cc.nz, 2, cc.nx, 2).mean((1, 3)); dr_c, sm_c = layout(cc, sp, df, 1)
        lke_c = lk_c + np.log(sr) * sm_c
        t = time.time(); u_f = solve(cf, dict(log_k_eff=lke_f, drain=dr_f, q=q)); R["t_fine_solver"].append(time.time() - t)
        t = time.time(); u_c = solve(cc, dict(log_k_eff=lke_c, drain=dr_c, q=q)); R["t_coarse_solver"].append(time.time() - t)
        T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt)[None]
        with torch.no_grad():
            p_f = pred(T(lke_f), T(dr_f, torch.bool), T(q))[0].numpy()
            p_c = pred(T(lke_c), T(dr_c, torch.bool), T(q))[0].numpy()
        R["op_fine"].append(rel(p_f, u_f)); R["op_coarse_up"].append(rel(up(p_c), u_f))
        R["solver_coarse_up"].append(rel(up(u_c), u_f))
        if i % 10 == 0:
            print(i, {k: round(v[-1], 4) for k, v in R.items()}, flush=True)
    out = {k: dict(mean=float(np.mean(v)), p95=float(np.quantile(v, 0.95))) for k, v in R.items()}
    out.update(model=a.model, n=a.n, fine_grid=[cf.nz, cf.nx], kl_energy_fine=float(klf.energy))
    json.dump(out, open(f"{a.out}/superres.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
