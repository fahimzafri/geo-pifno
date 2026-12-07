"""Reference finite-volume solver for 2-D heterogeneous consolidation with drains and staged loading.

    du/dt = d/dx(c_h du/dx) + d/dz(c_v du/dz) + dq/dt,   c = k / (m_v * gamma_w)

u = excess pore pressure (kPa), q(t) = applied embankment load (kPa). The source term is dq/dt * q_shape(z):
uniform with depth (wide fill) unless cfg.q_shape gives a depth profile (e.g. elastic stress under an embankment).
BCs: ground surface drained (u=0), base drained or impervious, lateral sides no-flux,
drain cells u=0 (PVDs, plane-strain equivalent), smear handled through a reduced k next to drains.
Backward Euler on the same uniform time grid as the network outputs, so the PINO residual
in physics.py is exactly the discrete equation solved here.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from config import Config


def face_coefficients(cfg: Config, log_k_eff):
    """Harmonic-mean face diffusivities divided by grid spacing squared."""
    kv = np.exp(log_k_eff)
    kh = cfg.kh_over_kv * kv
    cv = kv / (cfg.mv * cfg.gamma_w)
    ch = kh / (cfg.mv * cfg.gamma_w)
    hm = lambda a, b: 2 * a * b / (a + b)
    Fe = np.zeros_like(cv); Fe[:, :-1] = hm(ch[:, :-1], ch[:, 1:]) / cfg.dx ** 2
    Fw = np.zeros_like(cv); Fw[:, 1:] = Fe[:, :-1]
    Fs = np.zeros_like(cv); Fs[:-1, :] = hm(cv[:-1, :], cv[1:, :]) / cfg.dz ** 2
    Fn = np.zeros_like(cv); Fn[1:, :] = Fs[:-1, :]
    Fn[0, :] = 2 * cv[0, :] / cfg.dz ** 2               # drained surface (ghost u=0)
    if cfg.bottom_drained:
        Fs_b = 2 * cv[-1, :] / cfg.dz ** 2
    else:
        Fs_b = np.zeros(cfg.nx)
    return Fe, Fw, Fs, Fn, Fs_b


def assemble_L(cfg: Config, log_k_eff):
    nz, nx = cfg.nz, cfg.nx
    Fe, Fw, Fs, Fn, Fs_b = face_coefficients(cfg, log_k_eff)
    idx = np.arange(nz * nx).reshape(nz, nx)
    diag = -(Fe + Fw + Fs + Fn)
    diag[-1, :] -= Fs_b
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
    for F, di, dj in [(Fe, 0, 1), (Fw, 0, -1), (Fs, 1, 0), (Fn, -1, 0)]:
        ii, jj = np.nonzero(F)
        ni, nj = ii + di, jj + dj
        ok = (ni >= 0) & (ni < nz) & (nj >= 0) & (nj < nx)
        rows.append(idx[ii[ok], jj[ok]]); cols.append(idx[ni[ok], nj[ok]]); vals.append(F[ii[ok], jj[ok]])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(nz * nx, nz * nx))


def solve(cfg: Config, case):
    """Return u with shape (nt, nz, nx) at cfg.times."""
    n = cfg.nz * cfg.nx
    L = assemble_L(cfg, case["log_k_eff"])
    A = (sp.identity(n) - cfg.dt * L).tolil()
    d = case["drain"].ravel()
    for i in np.nonzero(d)[0]:          # Dirichlet rows for drain cells
        A.rows[i] = [i]; A.data[i] = [1.0]
    lu = spla.splu(A.tocsc())
    q = np.concatenate([[0.0], case["q"]])
    shape = np.broadcast_to(cfg.load_shape(), (cfg.nz, cfg.nx)).ravel()
    u = np.zeros(n)
    out = np.empty((cfg.nt, cfg.nz, cfg.nx))
    for k in range(cfg.nt):
        rhs = u + (q[k + 1] - q[k]) * shape
        rhs[d] = 0.0
        u = lu.solve(rhs)
        out[k] = u.reshape(cfg.nz, cfg.nx)
    return out


def settlement(cfg: Config, u, q):
    """Primary consolidation settlement profile s(x, t) in mm: sum m_v (q * q_shape(z) - u) dz."""
    q = np.asarray(q)
    eff = q[..., :, None, None] * cfg.load_shape() - u
    return 1000.0 * cfg.mv * eff.sum(axis=-2) * cfg.dz
