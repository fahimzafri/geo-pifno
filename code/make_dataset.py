"""Generate training / test data with the reference solver.

python make_dataset.py --n_train 1000 --n_test 200 --out data/consol.npz
"""
import argparse, time
import numpy as np
from config import Config
from fields import KLField, sample_case
from solver import solve


def _solve_one(c):
    t0 = time.time()
    return solve(Config(), c).astype(np.float32), time.time() - t0


def generate(cfg, kl, n, seed, workers=1):
    """Cases are sampled serially (reproducible), then solved in parallel processes."""
    rng = np.random.default_rng(seed)
    keys = ["xi", "log_k_eff", "drain", "q", "spacing", "depth_frac", "smear_ratio"]
    cases = [sample_case(cfg, kl, rng) for _ in range(n)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            res = p.map(_solve_one, cases, chunksize=8)
    else:
        res = [_solve_one(c) for c in cases]
    D = {k: np.asarray([c[k] for c in cases]) for k in keys}
    D["u"] = np.stack([r[0] for r in res])
    D["solve_time_per_case"] = float(np.mean([r[1] for r in res]))   # single-core time per solve
    return D


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--out", default="data/consol.npz")
    ap.add_argument("--workers", type=int, default=1, help="parallel solver processes (e.g. 8 on an M4)")
    a = ap.parse_args()
    cfg = Config(); kl = KLField(cfg)
    print(f"KL modes={cfg.n_kl}, captured variance={kl.energy:.2f}")
    tr = generate(cfg, kl, a.n_train, 1, a.workers)
    te = generate(cfg, kl, a.n_test, 2, a.workers)
    import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **{f"train_{k}": v for k, v in tr.items()},
                        **{f"test_{k}": v for k, v in te.items()})
    print(f"saved {a.out}; solver time per case {tr['solve_time_per_case']*1e3:.1f} ms")
