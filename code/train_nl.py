"""Train the space-time operator ("general" mode) on nonlinear large-strain data.

python train_nl.py --data data/nl.npz --backbone fno3d --epochs 100 --out runs/nl_st
Inputs: ln k0 field (incl. smear), drains, load history q(t), compression index Cc (scalar channel).
Outputs: u(x, z, t). Settlement is post-processed with the same large-strain kinematics as nl_solver,
so the comparison below is in mm against the solver's settlement.
"""
import argparse, json, os, time
import numpy as np
import torch
from config import Config
from fno3d import SpaceTimeOperator
from nl_solver import NLParams, initial_state
from device import pick_device, cpu_state

CC_MID, CC_HALF = 1.0, 0.4


def load(path, split):
    d = np.load(path)
    f = lambda k, dt=torch.float32: torch.tensor(d[f"{split}_{k}"], dtype=dt)
    return dict(log_k_eff=f("log_k_eff"), drain=f("drain", torch.bool), q=f("q"), u=f("u"), s=f("s"),
                Cc=f("Cc")), float(d[f"{split}_solve_time_per_case"])


def settlement_torch(cfg, u, q, Cc):
    """Large-strain settlement (mm) from u, consistent with nl_solver. u: (B, nt, nz, nx)."""
    out = []
    for b in range(u.shape[0]):
        s0, e0, hs = [torch.tensor(a, dtype=torch.float32) for a in initial_state(cfg, Cc[b].item())]
        sig = (s0 + q[b][:, None, None] - u[b]).clamp(min=1e-3)
        e = e0 - Cc[b] * torch.log10(sig / s0)
        out.append(1000.0 * (cfg.dz - hs * (1.0 + e)).sum(1))
    return torch.stack(out)                                     # (B, nt, nx)


def rel(p, t):
    B = p.shape[0]
    return torch.norm((p - t).reshape(B, -1), dim=1) / torch.norm(t.reshape(B, -1), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nl.npz")
    ap.add_argument("--out", default="runs/nl_st")
    ap.add_argument("--backbone", default="fno3d", choices=["fno3d", "fno2d"])
    ap.add_argument("--mode", default="monotone", choices=["monotone", "general"])
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--modes", type=int, nargs=3, default=[8, 12, 8])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    a = ap.parse_args(); torch.manual_seed(0)
    dev = pick_device(a.device)
    cfg = Config()
    (tr, _), (te, t_solver) = load(a.data, "train"), load(a.data, "test")
    stats = dict(mu=tr["log_k_eff"].mean().item(), sd=tr["log_k_eff"].std().item())
    norm = lambda lk: (lk - stats["mu"]) / stats["sd"]
    cc_n = lambda c: ((c - CC_MID) / CC_HALF)[:, None]
    model = SpaceTimeOperator(cfg.nt, a.mode, a.width, tuple(a.modes), backbone=a.backbone, n_extra=1).to(dev)
    n = tr["u"].shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(n / a.batch)))
    hist = []
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time(); L = []
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            lk, dr, qb, ub, cc = (tr[k][b].to(dev) for k in ("log_k_eff", "drain", "q", "u", "Cc"))
            u = model(norm(lk), dr, qb, cc_n(cc))
            loss = rel(u, ub).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L.append(loss.item())
        hist.append(dict(epoch=ep, train=float(np.mean(L)), sec=time.time() - t0))
        print(f"ep {ep:3d} train relL2 {np.mean(L):.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        t0 = time.time()
        U = torch.cat([model(*(t.to(dev) for t in (norm(te["log_k_eff"][i:i+10]), te["drain"][i:i+10], te["q"][i:i+10],
                                                   cc_n(te["Cc"][i:i+10])))).cpu()
                       for i in range(0, te["u"].shape[0], 10)])
        sec = (time.time() - t0) / U.shape[0]
        S = settlement_torch(cfg, U, te["q"], te["Cc"])
    r = rel(U, te["u"])
    ds = S[:, 1:] - S[:, :-1]
    res = dict(rel_l2_mean=r.mean().item(), rel_l2_p95=r.quantile(0.95).item(),
               settle_final_mae_mm=(S[:, -1] - te["s"][:, -1]).abs().mean().item(),
               settle_final_mean_mm=te["s"][:, -1].mean().item(),
               settle_all_mae_mm=(S - te["s"]).abs().mean().item(),
               rebound_frac=(ds < -1.0).float().mean().item(),
               surrogate_ms_per_case=1e3 * sec, solver_ms_per_case=1e3 * t_solver,
               speedup=t_solver / sec)
    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(model=cpu_state(model), stats=stats, width=a.width, modes=a.modes, arch="spacetime",
                    mode=a.mode, backbone=a.backbone, n_extra=1), f"{a.out}/model.pt")
    json.dump(dict(args=vars(a), history=hist, test=res), open(f"{a.out}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
