"""Train the space-time (Duhamel) operator and evaluate it on STAGED-load test cases.

python train_st.py --data data/consol.npz --epochs 40 --lam_phys 0.1 --out runs/st_pino

Training labels are unit-step responses G, computed with the reference solver from the same
k fields and drain layouts as the dataset (q = 1 kPa step). Evaluation superposes G over each
test case's own staged load history and compares with the stored solver solution.
"""
import argparse, json, os, time
import numpy as np
import torch
from config import Config
from solver import solve
from physics import residual
from fno3d import SpaceTimeOperator
from train import load
from device import pick_device, cpu_state


def cfg_from_data(path):
    """Config stored in the dataset (site-specific studies), else the default Config."""
    import dataclasses
    z = np.load(path)
    if "cfg_json" in z:
        kw = json.loads(str(z["cfg_json"]))
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
        return dataclasses.replace(Config(), **kw)
    return Config()


def step_labels(cfg, d):
    G = []
    for lk, dr in zip(d["log_k_eff"].numpy(), d["drain"].numpy()):
        G.append(solve(cfg, dict(log_k_eff=lk, drain=dr, q=np.ones(cfg.nt))))
    return torch.tensor(np.stack(G), dtype=torch.float32)


def rel(pred, true):
    B = pred.shape[0]
    return torch.norm((pred - true).reshape(B, -1), dim=1) / torch.norm(true.reshape(B, -1), dim=1)


@torch.no_grad()
def staged_metrics(cfg, predict, d, bs=20):
    U = []; t0 = time.time()
    for i in range(0, d["u"].shape[0], bs):
        sl = slice(i, i + bs)
        U.append(predict(d["log_k_eff"][sl], d["drain"][sl], d["q"][sl]))
    sec = (time.time() - t0) / d["u"].shape[0]
    u = torch.cat(U); q = d["q"]
    sh = torch.as_tensor(cfg.load_shape(), dtype=u.dtype, device=u.device)   # (nz, 1); ones for a wide fill
    qf = q[:, :, None, None] * sh
    s_hat = 1000 * cfg.mv * (qf - u).sum(2) * cfg.dz
    s_true = 1000 * cfg.mv * (qf - d["u"]).sum(2) * cfg.dz
    qm = (q * sh.mean()).clamp(min=1e-3)
    U_hat = 1 - u.mean((2, 3)) / qm; U_true = 1 - d["u"].mean((2, 3)) / qm
    rebound = (s_hat[:, 1:] - s_hat[:, :-1] < -1.0).float().mean().item()   # >1 mm decrease between steps
    rebound_true = (s_true[:, 1:] - s_true[:, :-1] < -1.0).float().mean().item()
    r = rel(u, d["u"])
    return dict(rel_l2_mean=r.mean().item(), rel_l2_p95=r.quantile(0.95).item(),
                settle_final_mae_mm=(s_hat[:, -1] - s_true[:, -1]).abs().mean().item(),
                settle_all_mae_mm=(s_hat - s_true).abs().mean().item(),
                U_mae=(U_hat - U_true).abs().mean().item(),
                rebound_frac=rebound, rebound_frac_solver=rebound_true, ms_per_case=1e3 * sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--out", default="runs/st_pino")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--modes", type=int, nargs=3, default=[8, 12, 8])
    ap.add_argument("--backbone", default="fno3d", choices=["fno3d", "fno2d", "deeponet"])
    ap.add_argument("--p", type=int, default=128, help="DeepONet latent size (backbone deeponet)")
    ap.add_argument("--tw", type=int, default=128, help="DeepONet trunk width (backbone deeponet)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--sched", choices=["onecycle", "cosine"], default="onecycle")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    ap.add_argument("--lam_phys", type=float, default=0.1)
    ap.add_argument("--n_label", type=int, default=-1)
    ap.add_argument("--n_train", type=int, default=-1, help="use only the first N training cases (size sweep)")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--compare", default="", help="path to a 2-D FNO model.pt to evaluate alongside")
    a = ap.parse_args(); torch.manual_seed(0)
    dev = pick_device(a.device)
    cfg = cfg_from_data(a.data)
    tr, te = load(a.data, "train"), load(a.data, "test")
    if a.n_train > 0:
        tr = {k: v[:a.n_train] for k, v in tr.items()}
    t0 = time.time(); G_tr = step_labels(cfg, tr); G_te = step_labels(cfg, te)
    print(f"step-response labels: {time.time()-t0:.1f}s")
    n = G_tr.shape[0]; n_label = n if a.n_label < 0 else a.n_label
    labelled = torch.zeros(n, dtype=torch.bool); labelled[:n_label] = True
    stats = dict(mu=tr["log_k_eff"].mean().item(), sd=tr["log_k_eff"].std().item())
    norm = lambda lk: (lk - stats["mu"]) / stats["sd"]
    ones = torch.ones(1, cfg.nt, device=dev)

    don = dict(p=a.p, tw=a.tw) if a.backbone == "deeponet" else {}
    model = SpaceTimeOperator(cfg.nt, "duhamel", a.width, tuple(a.modes), backbone=a.backbone, **don).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * int(np.ceil(n / a.batch))
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps) if a.sched == "onecycle"
             else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps))
    print(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M labelled={n_label}/{n}")
    hist = []
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time(); L = []
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            lk, dr, Gb = tr["log_k_eff"][b].to(dev), tr["drain"][b].to(dev), G_tr[b].to(dev)
            G = model.step_response(norm(lk), dr)
            m = labelled[b].to(dev)
            ld = rel(G[m], Gb[m]).mean() if m.any() else torch.zeros((), device=dev)
            lp = torch.zeros((), device=dev)
            if a.lam_phys > 0:
                r = residual(cfg, G, ones.expand(len(b), -1), lk, dr)
                lp = (r ** 2).mean() * 1e2
            loss = ld + a.lam_phys * lp
            if loss.requires_grad:
                opt.zero_grad(); loss.backward()
                if a.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step()
            sched.step(); L.append([ld.item(), lp.item()])
        with torch.no_grad():
            model.eval()
            Gp = torch.cat([model.step_response(norm(te["log_k_eff"][i:i+20].to(dev)), te["drain"][i:i+20].to(dev)).cpu()
                            for i in range(0, G_te.shape[0], 20)])
            g_err = rel(Gp, G_te).mean().item()
        L = np.mean(L, 0)
        hist.append(dict(epoch=ep, data=L[0], phys=L[1], test_G_rel_l2=g_err, sec=time.time() - t0))
        print(f"ep {ep:3d} data {L[0]:.4f} phys {L[1]:.2e} test G relL2 {g_err:.4f} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(model=cpu_state(model), stats=stats, width=a.width, modes=a.modes,
                    arch="spacetime", mode="duhamel", backbone=a.backbone, don=don), f"{a.out}/model.pt")
    predict = lambda lk, dr, q: model(norm(lk.to(dev)), dr.to(dev), q.to(dev)).cpu()
    res = {"spacetime": staged_metrics(cfg, predict, te)}
    if a.compare:
        from fno3d import load_surrogate
        res["fno2d"] = staged_metrics(cfg, load_surrogate(a.compare), te)
    res["solver_ms_per_case"] = 1e3 * float(np.load(a.data)["test_solve_time_per_case"])
    json.dump(dict(args=vars(a), history=hist, staged_test=res, params=sum(p.numel() for p in model.parameters()),
                   train_seconds=float(sum(h["sec"] for h in hist))), open(f"{a.out}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
