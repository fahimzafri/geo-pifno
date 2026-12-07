"""Comparison baselines trained on the same linear data and scored with the same staged-load metrics.

DeepONet (in the style of Park et al. 2025, Lu et al. 2021): branch net = CNN encoder of the
    (ln k_eff, drain) fields concatenated with the load history q(t)/q_scale; trunk net = MLP of
    normalised (x, z, t). u = <branch, trunk> + b, times a hard drain mask.
U-Net: convolutional encoder-decoder with the same input channels as the baseline FNO
    (ln k_eff, drain, x, z, q(t_1..t_T) broadcast) and the T time levels as output channels.

python baselines.py --arch deeponet --data data/consol.npz --epochs 100 --out runs/deeponet_full
python baselines.py --arch unet     --data data/consol.npz --epochs 100 --out runs/unet_full
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config
from fno import build_inputs
from train import load, rel_l2
from train_st import staged_metrics
from device import pick_device, cpu_state


class DeepONet(nn.Module):
    def __init__(self, cfg, p=128, width=64):
        super().__init__()
        self.cfg, self.p = cfg, p
        self.enc = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),        # 16x32
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),       # 8x16
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),       # 4x8
            nn.Flatten())
        n_enc = 64 * (cfg.nz // 8) * (cfg.nx // 8)
        self.branch = nn.Sequential(nn.Linear(n_enc + cfg.nt, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                    nn.Linear(256, p))
        self.trunk = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                   nn.Linear(width, width), nn.Tanh(), nn.Linear(width, p))
        self.b0 = nn.Parameter(torch.zeros(1))
        t, z, x = torch.meshgrid(torch.linspace(0, 1, cfg.nt), torch.linspace(0, 1, cfg.nz),
                                 torch.linspace(0, 1, cfg.nx), indexing="ij")
        self.register_buffer("coords", torch.stack([x, z, t], -1).reshape(-1, 3))

    def forward(self, k_n, drain, q):
        B = k_n.shape[0]; cfg = self.cfg
        e = self.enc(torch.stack([k_n, drain.float()], 1))
        br = self.branch(torch.cat([e, q / cfg.q_scale], 1))                 # (B, p)
        tr = self.trunk(self.coords)                                          # (N, p)
        u = (br @ tr.T + self.b0).reshape(B, cfg.nt, cfg.nz, cfg.nx)
        return u * (~drain).unsqueeze(1)


class UNet(nn.Module):
    def __init__(self, in_ch, out_ch, w=32):
        super().__init__()
        blk = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU(),
                                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.e1, self.e2, self.e3 = blk(in_ch, w), blk(w, 2 * w), blk(2 * w, 4 * w)
        self.mid = blk(4 * w, 4 * w)
        self.u3, self.d3 = nn.ConvTranspose2d(4 * w, 4 * w, 2, 2), blk(8 * w, 2 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(2 * w, 2 * w, 2, 2), blk(4 * w, w)
        self.u1, self.d1 = nn.ConvTranspose2d(w, w, 2, 2), blk(2 * w, w)
        self.out = nn.Conv2d(w, out_ch, 1)

    def forward(self, x, drain):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1) * (~drain).unsqueeze(1)


def make_predict(arch, model, stats, cfg, dev):
    norm = lambda lk: (lk - stats["mu"]) / stats["sd"]
    if arch == "deeponet":
        return lambda lk, dr, q: model(norm(lk.to(dev)), dr.to(dev), q.to(dev)) * cfg.q_scale
    return lambda lk, dr, q: model(build_inputs(lk.to(dev), dr.to(dev), q.to(dev), stats, cfg.q_scale), dr.to(dev)) * cfg.q_scale


def build(arch, cfg, hp=None):
    hp = hp or {}
    if arch == "deeponet":
        return DeepONet(cfg, p=hp.get("p", 128), width=hp.get("tw", 64))
    return UNet(4 + cfg.nt, cfg.nt, w=hp.get("width", 32))


def load_baseline(path, dev="cpu"):
    ck = torch.load(path, map_location="cpu"); cfg = Config()
    m = build(ck["arch"], cfg, ck.get("hp")); m.load_state_dict(ck["model"]); m.eval().to(dev)
    f = make_predict(ck["arch"], m, ck["stats"], cfg, dev)
    return lambda lk, dr, q: f(lk, dr, q).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["deeponet", "unet"], required=True)
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_train", type=int, default=-1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--width", type=int, default=32, help="U-Net base width")
    ap.add_argument("--p", type=int, default=128, help="DeepONet latent size")
    ap.add_argument("--tw", type=int, default=64, help="DeepONet trunk width")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--sched", choices=["onecycle", "cosine"], default="onecycle")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    a = ap.parse_args(); torch.manual_seed(0)
    hp = dict(width=a.width, p=a.p, tw=a.tw)
    dev = pick_device(a.device); cfg = Config()
    tr, te = load(a.data, "train"), load(a.data, "test")
    if a.n_train > 0:
        tr = {k: v[:a.n_train] for k, v in tr.items()}
    n = tr["u"].shape[0]
    stats = dict(mu=tr["log_k_eff"].mean().item(), sd=tr["log_k_eff"].std().item())
    model = build(a.arch, cfg, hp).to(dev)
    predict = make_predict(a.arch, model, stats, cfg, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * int(np.ceil(n / a.batch))
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps) if a.sched == "onecycle"
             else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{a.arch}: params={n_par/1e6:.2f}M, n_train={n}")
    hist = []; t_train = time.time()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n); t0 = time.time(); L = []
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            loss = rel_l2(predict(tr["log_k_eff"][b], tr["drain"][b], tr["q"][b]), tr["u"][b].to(dev))
            opt.zero_grad(); loss.backward()
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step(); sched.step(); L.append(loss.item())
        model.eval()
        with torch.no_grad():
            te_err = float(np.mean([rel_l2(predict(te["log_k_eff"][i:i+50], te["drain"][i:i+50], te["q"][i:i+50]).cpu(),
                                           te["u"][i:i+50]).item() for i in range(0, te["u"].shape[0], 50)]))
        hist.append(dict(epoch=ep, train=float(np.mean(L)), test_rel_l2=te_err, sec=time.time() - t0))
        print(f"ep {ep:3d} train {np.mean(L):.4f} test relL2 {te_err:.4f} ({time.time()-t0:.1f}s)", flush=True)
    t_train = time.time() - t_train
    model.eval()
    with torch.no_grad():
        res = staged_metrics(cfg, lambda lk, dr, q: predict(lk, dr, q).cpu(), te)
    os.makedirs(a.out, exist_ok=True)
    torch.save(dict(model=cpu_state(model), stats=stats, arch=a.arch, hp=hp), f"{a.out}/model.pt")
    json.dump(dict(args=vars(a), params=n_par, train_seconds=t_train, history=hist, staged_test={a.arch: res}),
              open(f"{a.out}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
