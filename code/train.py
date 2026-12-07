"""Train FNO / PI-FNO.

python train.py --data data/consol.npz --epochs 100 --lam_phys 0.1 --n_label 1000 --out runs/pifno
  --lam_phys 0     -> purely data-driven FNO (baseline)
  --n_label N      -> only N training cases carry labels; all cases still feed the physics loss
"""
import argparse, json, os, time
import numpy as np
import torch
from config import Config
from fno import FNO2d, build_inputs
from physics import residual
from solver import settlement
from device import pick_device, cpu_state


def load(path, split):
    d = np.load(path)
    t = lambda k, dt=torch.float32: torch.tensor(d[f"{split}_{k}"], dtype=dt)
    return dict(log_k_eff=t("log_k_eff"), drain=t("drain", torch.bool), q=t("q"), u=t("u"))


def rel_l2(pred, true):
    B = pred.shape[0]
    return (torch.norm((pred - true).reshape(B, -1), dim=1) / torch.norm(true.reshape(B, -1), dim=1)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--out", default="runs/pifno")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, nargs=2, default=[12, 16])
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam_phys", type=float, default=0.1)
    ap.add_argument("--n_label", type=int, default=-1)
    ap.add_argument("--n_train", type=int, default=-1, help="use only the first N training cases (size sweep)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    cfg = Config()
    tr, te = load(a.data, "train"), load(a.data, "test")
    if a.n_train > 0:
        tr = {k: v[:a.n_train] for k, v in tr.items()}
    n = tr["u"].shape[0]
    n_label = n if a.n_label < 0 else a.n_label
    labelled = torch.zeros(n, dtype=torch.bool); labelled[:n_label] = True
    stats = dict(mu=tr["log_k_eff"].mean().item(), sd=tr["log_k_eff"].std().item())

    model = FNO2d(4 + cfg.nt, cfg.nt, width=a.width, modes=tuple(a.modes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * int(np.ceil(n / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M, labelled={n_label}/{n}")

    hist = []
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time(); L = []
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            lk, dr, qb, ub = (tr[k][b].to(dev) for k in ("log_k_eff", "drain", "q", "u"))
            x = build_inputs(lk, dr, qb, stats, cfg.q_scale)
            u_hat = model(x, dr) * cfg.q_scale
            m = labelled[b].to(dev)
            loss_d = rel_l2(u_hat[m], ub[m]) if m.any() else torch.zeros((), device=dev)
            loss_p = torch.zeros((), device=dev)
            if a.lam_phys > 0:
                r = residual(cfg, u_hat, qb, lk, dr)
                loss_p = (r ** 2).mean() / cfg.q_scale ** 2 * 1e2
            loss = loss_d + a.lam_phys * loss_p
            if loss.requires_grad:      # batch may hold no labels when lam_phys = 0
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            L.append([loss_d.item(), loss_p.item()])
        te_err = evaluate(model, te, stats, cfg, dev)
        L = np.mean(L, 0)
        hist.append(dict(epoch=ep, data=L[0], phys=L[1], test_rel_l2=te_err, sec=time.time() - t0))
        print(f"ep {ep:3d} data {L[0]:.4f} phys {L[1]:.2e} test relL2 {te_err:.4f} ({time.time()-t0:.1f}s)")

    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(model=cpu_state(model), stats=stats, width=a.width, modes2d=list(a.modes)), f"{a.out}/model.pt")
    json.dump(dict(args=vars(a), history=hist), open(f"{a.out}/history.json", "w"), indent=1)


@torch.no_grad()
def evaluate(model, d, stats, cfg, dev="cpu", bs=50):
    model.eval(); errs = []
    for i in range(0, d["u"].shape[0], bs):
        sl = slice(i, i + bs)
        lk, dr, qb = (d[k][sl].to(dev) for k in ("log_k_eff", "drain", "q"))
        u_hat = (model(build_inputs(lk, dr, qb, stats, cfg.q_scale), dr) * cfg.q_scale).cpu()
        errs.append(rel_l2(u_hat, d["u"][sl]).item() * u_hat.shape[0])
    return sum(errs) / d["u"].shape[0]


if __name__ == "__main__":
    main()
