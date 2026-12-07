"""Evaluate trained operators: field error, settlement error, speed, and figures.

python evaluate.py --data data/consol.npz --runs runs/fno_full runs/pifno_full runs/fno_80 runs/pifno_80 --out runs/eval
"""
import argparse, json, os, time
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import Config
from fno import FNO2d, build_inputs
from train import load


def load_model(path, cfg):
    ck = torch.load(f"{path}/model.pt", map_location="cpu")
    m = FNO2d(4 + cfg.nt, cfg.nt, width=ck["width"], modes=tuple(ck.get("modes2d", (12, 16)))); m.load_state_dict(ck["model"]); m.eval()
    return m, ck["stats"]


@torch.no_grad()
def predict(m, stats, d, cfg):
    x = build_inputs(d["log_k_eff"], d["drain"], d["q"], stats, cfg.q_scale)
    t0 = time.time(); u = m(x, d["drain"]) * cfg.q_scale; dt = time.time() - t0
    return u, dt / x.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="runs/eval")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = Config(); te = load(a.data, "test")
    solver_ms = 1e3 * float(np.load(a.data)["test_solve_time_per_case"])
    rows = []
    for r in a.runs:
        m, st = load_model(r, cfg)
        u, sec = predict(m, st, te, cfg)
        B = u.shape[0]
        rel = (torch.norm((u - te["u"]).reshape(B, -1), dim=1) / torch.norm(te["u"].reshape(B, -1), dim=1))
        s_hat = 1000 * cfg.mv * (te["q"][:, :, None, None] - u).sum(2) * cfg.dz
        s_true = 1000 * cfg.mv * (te["q"][:, :, None, None] - te["u"]).sum(2) * cfg.dz
        s_err = (s_hat[:, -1] - s_true[:, -1]).abs().mean().item()
        # degree of consolidation error (global, all times)
        U_hat = 1 - u.mean((2, 3)) / te["q"].clamp(min=1e-3)
        U_true = 1 - te["u"].mean((2, 3)) / te["q"].clamp(min=1e-3)
        rows.append(dict(run=os.path.basename(r), rel_l2_mean=rel.mean().item(), rel_l2_p95=rel.quantile(0.95).item(),
                         settle_final_mae_mm=s_err, U_mae=(U_hat - U_true).abs().mean().item(),
                         ms_per_case=1e3 * sec, solver_ms_per_case=solver_ms))
        plot_case(cfg, te, u, a.out, os.path.basename(r))
    json.dump(rows, open(f"{a.out}/metrics.json", "w"), indent=1)
    for row in rows:
        print(row)
    plot_curves(a.runs, a.out)


def plot_case(cfg, te, u, out, tag, i=0):
    ext = [0, cfg.width, cfg.depth, 0]; ts = [5, 20, 47]
    fig, ax = plt.subplots(3, len(ts) + 1, figsize=(15, 7))
    ax[0, 0].imshow(te["log_k_eff"][i], extent=ext, aspect="auto"); ax[0, 0].set_title("ln k_eff (input)")
    ax[1, 0].plot(cfg.times, te["q"][i]); ax[1, 0].set_title("load q(t) (kPa)"); ax[1, 0].set_xlabel("days")
    ax[2, 0].imshow(te["drain"][i], extent=ext, aspect="auto", cmap="gray_r"); ax[2, 0].set_title("drains")
    for j, t in enumerate(ts):
        vmax = te["u"][i, t].max().item() + 1e-6
        for k, (f, nm) in enumerate([(te["u"][i, t], "solver"), (u[i, t], "FNO"), ((u[i, t] - te["u"][i, t]).abs(), "|error|")]):
            im = ax[k, j + 1].imshow(f, extent=ext, aspect="auto", cmap="magma" if k < 2 else "Reds",
                                    vmin=0, vmax=vmax if k < 2 else None)
            ax[k, j + 1].set_title(f"u {nm}, t={cfg.times[t]:.0f} d"); plt.colorbar(im, ax=ax[k, j + 1])
    plt.tight_layout(); plt.savefig(f"{out}/fields_{tag}.png", dpi=130); plt.close()


def plot_curves(runs, out):
    plt.figure(figsize=(6, 4))
    for r in runs:
        h = json.load(open(f"{r}/history.json"))["history"]
        plt.plot([e["test_rel_l2"] for e in h], label=os.path.basename(r))
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("test relative L2"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{out}/learning_curves.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
