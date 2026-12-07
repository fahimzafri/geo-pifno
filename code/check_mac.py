"""Check the environment and benchmark each model on MPS vs CPU before committing to long runs.

python check_mac.py
Prints the device that "auto" will choose and seconds per training batch for each model,
plus a rough epoch-time estimate for the sizes used in run_mac.sh.
"""
import platform, time
import torch
from config import Config
from device import pick_device, _spectral_selftest
from fno import FNO2d, build_inputs
from fno3d import SpaceTimeOperator
from physics import residual


def bench(dev, kind, batch, reps=3):
    cfg = Config(); torch.manual_seed(0)
    lk = (torch.randn(batch, cfg.nz, cfg.nx) - 14).to(dev)
    dr = torch.zeros(batch, cfg.nz, cfg.nx, dtype=torch.bool); dr[:, :, ::12] = True; dr = dr.to(dev)
    q = (torch.rand(batch, cfg.nt).cumsum(1) * 2).to(dev)
    if kind == "fno2d (load channels)":
        m = FNO2d(4 + cfg.nt, cfg.nt, width=32).to(dev)
        f = lambda: residual(cfg, m(build_inputs(lk, dr, q, dict(mu=-14, sd=1), 100.0), dr) * 100, q, lk, dr).pow(2).mean()
    elif kind.startswith("duhamel"):
        bb = "fno3d" if "3d" in kind else "fno2d"
        m = SpaceTimeOperator(cfg.nt, "duhamel", 16 if bb == "fno3d" else 32,
                              (8, 12, 8) if bb == "fno3d" else (12, 16, 8), backbone=bb).to(dev)
        f = lambda: residual(cfg, m.step_response(lk, dr), torch.ones_like(q), lk, dr).pow(2).mean()
    else:
        m = SpaceTimeOperator(cfg.nt, "monotone", 16, (8, 12, 8), backbone="fno3d", n_extra=1).to(dev)
        f = lambda: m(lk, dr, q, torch.zeros(batch, 1, device=dev)).pow(2).mean()
    f().backward()                                   # warm-up
    t0 = time.time()
    for _ in range(reps):
        m.zero_grad(); f().backward()
    if dev.type == "mps":
        torch.mps.synchronize()
    return (time.time() - t0) / reps


if __name__ == "__main__":
    print(f"python {platform.python_version()}, torch {torch.__version__}, machine {platform.machine()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    if torch.backends.mps.is_available():
        try:
            _spectral_selftest(torch.device("mps")); print("MPS spectral self-test: PASS")
        except Exception as e:                       # noqa: BLE001
            print(f"MPS spectral self-test: FAIL ({type(e).__name__}: {e})")
    dev = pick_device("auto")
    plan = [("fno2d (load channels)", 16, 2000), ("duhamel fno2d", 16, 2000),
            ("duhamel fno3d", 8, 2000), ("monotone fno3d (nonlinear)", 8, 1000)]
    devs = [dev] + ([torch.device("cpu")] if dev.type != "cpu" else [])
    print(f"\n{'model':30s} {'device':6s} {'s/batch':>8s} {'est. min/epoch':>15s}")
    for kind, batch, n in plan:
        for d in devs:
            try:
                s = bench(d, kind, batch)
                print(f"{kind:30s} {d.type:6s} {s:8.2f} {s * n / batch / 60:15.1f}")
            except Exception as e:                   # noqa: BLE001
                print(f"{kind:30s} {d.type:6s} failed: {type(e).__name__}: {str(e)[:60]}")
    print("\nUse the faster device per model via --device in run_mac.sh if it differs from 'auto'.")
