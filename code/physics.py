"""PINO-style physics loss: the backward-Euler finite-volume residual, written in PyTorch.

Because it is the same discrete operator as solver.py, the residual of the reference
solution is ~0 to round-off. This lets the physics term (i) cut the amount of labelled
data needed and (ii) drive test-time fine-tuning on a new site where only the inputs
(k field, drains, load) are known.
"""
import torch
from config import Config


def face_coeffs_torch(cfg: Config, log_k_eff):
    """log_k_eff: (B, nz, nx) tensor -> face coefficient tensors (B, nz, nx)."""
    kv = torch.exp(log_k_eff)
    cv = kv / (cfg.mv * cfg.gamma_w)
    ch = cfg.kh_over_kv * cv
    hm = lambda a, b: 2 * a * b / (a + b)
    Fe = torch.zeros_like(cv); Fe[..., :, :-1] = hm(ch[..., :, :-1], ch[..., :, 1:]) / cfg.dx ** 2
    Fw = torch.zeros_like(cv); Fw[..., :, 1:] = Fe[..., :, :-1]
    Fs = torch.zeros_like(cv); Fs[..., :-1, :] = hm(cv[..., :-1, :], cv[..., 1:, :]) / cfg.dz ** 2
    Fn = torch.zeros_like(cv); Fn[..., 1:, :] = Fs[..., :-1, :]
    Fn[..., 0, :] = 2 * cv[..., 0, :] / cfg.dz ** 2
    Fsb = torch.zeros_like(cv)
    if cfg.bottom_drained:
        Fsb[..., -1, :] = 2 * cv[..., -1, :] / cfg.dz ** 2
    return Fe, Fw, Fs, Fn, Fsb


def apply_L(u, F):
    """u: (B, T, nz, nx); F from face_coeffs_torch (broadcast over T)."""
    Fe, Fw, Fs, Fn, Fsb = [f.unsqueeze(1) for f in F]
    uE = torch.zeros_like(u); uE[..., :, :-1] = u[..., :, 1:]
    uW = torch.zeros_like(u); uW[..., :, 1:] = u[..., :, :-1]
    uS = torch.zeros_like(u); uS[..., :-1, :] = u[..., 1:, :]
    uN = torch.zeros_like(u); uN[..., 1:, :] = u[..., :-1, :]
    return Fe * (uE - u) + Fw * (uW - u) + Fs * (uS - u) + Fn * (uN - u) - Fsb * u


def residual(cfg: Config, u, q, log_k_eff, drain):
    """Scaled backward-Euler residual.

    u: (B, T, nz, nx) excess pore pressure in kPa; q: (B, T) load in kPa;
    log_k_eff, drain: (B, nz, nx). Returns residual in kPa per time step on non-drain cells.
    """
    F = face_coeffs_torch(cfg, log_k_eff)
    u_prev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], dim=1)
    q_prev = torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], dim=1)
    dq = (q - q_prev)[..., None, None] * torch.as_tensor(cfg.load_shape(), dtype=u.dtype, device=u.device)
    r = (u - u_prev) - dq - cfg.dt * apply_L(u, F)
    return r * (~drain).unsqueeze(1)
