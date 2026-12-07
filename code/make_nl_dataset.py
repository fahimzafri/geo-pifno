"""Generate nonlinear large-strain data (Cc random per case, k0 random field, PVDs, staged load).

python make_nl_dataset.py --n_train 1000 --n_test 200 --out data/nl.npz
"""
import argparse, os, time
import numpy as np
from config import Config
from fields import KLField, sample_case
from nl_solver import solve_nl

CC_RANGE = (0.6, 1.4)


def _solve_one(c):
    t0 = time.time()
    u, s = solve_nl(Config(), c)
    return u.astype(np.float32), s.astype(np.float32), time.time() - t0


def generate(cfg, kl, n, seed, workers=1):
    """Cases are sampled serially (reproducible), then solved in parallel processes."""
    rng = np.random.default_rng(seed)
    keys = ["xi", "log_k_eff", "drain", "q", "spacing", "depth_frac", "smear_ratio", "Cc"]
    cases = []
    for _ in range(n):
        c = sample_case(cfg, kl, rng); c["Cc"] = rng.uniform(*CC_RANGE); cases.append(c)
    t0 = time.time(); res = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            for i, r in enumerate(p.imap(_solve_one, cases, chunksize=4)):
                res.append(r)
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{n}  wall {time.time()-t0:.0f}s", flush=True)
    else:
        res = [_solve_one(c) for c in cases]
    D = {k: np.asarray([c[k] for c in cases]) for k in keys}
    D["u"] = np.stack([r[0] for r in res]); D["s"] = np.stack([r[1] for r in res])
    D["solve_time_per_case"] = float(np.mean([r[2] for r in res]))   # single-core time per solve
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--out", default="data/nl.npz")
    ap.add_argument("--workers", type=int, default=1, help="parallel solver processes (e.g. 8 on an M4)")
    a = ap.parse_args()
    cfg = Config(); kl = KLField(cfg)
    tr = generate(cfg, kl, a.n_train, 11, a.workers); te = generate(cfg, kl, a.n_test, 12, a.workers)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()})
    print(f"saved {a.out}; nonlinear solver {tr['solve_time_per_case']:.2f} s/case")
