"""Nonlinear, large-strain consolidation of soft clay with PVDs under staged loading (plane strain).

Assumptions (wide fill, one-dimensional compression of each column, 2-D flow to drains):
  * Compressibility : e = e0 - Cc log10(sigma'/sigma'0)            (normally consolidated clay)
  * Permeability    : k = k0(x, z) * 10**((e - e0)/Ck),  Ck = ck_ratio * e0   (Taylor 1948)
  * Large strain    : each cell keeps its solids volume; its height h = hs (1 + e) shrinks as e drops,
                      and vertical flow paths and horizontal flow areas use the CURRENT heights
                      (Lagrangian / material coordinates, as in Gibson-type finite-strain theory).
  * Mass balance per cell, backward Euler, mass-conservative secant form:
        hs dx (e^n - e^{n+1}) / dt = sum_faces T_f (u_i - u_nb)
    with sigma' = sigma'0 + q - u, solved by Picard iteration on (secant a_v, T_f).
Drains: u = 0 cells. Surface drained, base impervious, sides no-flux (as in solver.py).
Units: m, days, kPa. Returns u (nt, nz, nx) and settlement (nt, nx) in mm.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from config import Config


class NLParams:
    gamma_sub = 6.0       # kN/m3 submerged unit weight
    sigma_top = 10.0      # kPa effective stress at the top of the clay (crust / working platform)
    e_ref = 2.4           # void ratio at sigma' = 10 kPa
    ck_ratio = 0.5        # Ck = 0.5 e0
    tol = 1e-3            # kPa, Picard convergence on u
    max_iter = 30


def initial_state(cfg: Config, Cc, P=NLParams):
    z = (np.arange(cfg.nz) + 0.5) * cfg.dz
    s0 = P.sigma_top + P.gamma_sub * z
    e0 = P.e_ref - Cc * np.log10(s0 / 10.0)
    s0 = np.repeat(s0[:, None], cfg.nx, 1); e0 = np.repeat(e0[:, None], cfg.nx, 1)
    hs = cfg.dz / (1.0 + e0)                         # solids height per cell (constant)
    return s0, e0, hs


def void_ratio(sig, s0, e0, Cc):
    return e0 - Cc * np.log10(np.maximum(sig, 1e-3) / s0)


def transmissibilities(cfg, k0_log, e, e0, h, P=NLParams):
    """Face transmissibilities T (m^2/day per kPa): flux = T * (u_i - u_nb)."""
    k = np.exp(k0_log) * 10.0 ** ((e - e0) / (P.ck_ratio * e0))
    kh, kv = cfg.kh_over_kv * k / cfg.gamma_w, k / cfg.gamma_w
    # horizontal faces: area = mean current height, distance = dx
    Th = np.zeros_like(k)
    hf = 0.5 * (h[:, :-1] + h[:, 1:])
    Th[:, :-1] = hf / (0.5 * cfg.dx / kh[:, :-1] + 0.5 * cfg.dx / kh[:, 1:])
    # vertical faces: area = dx, distance = half heights (series resistance)
    Tv = np.zeros_like(k)
    Tv[:-1, :] = cfg.dx / (0.5 * h[:-1, :] / kv[:-1, :] + 0.5 * h[1:, :] / kv[1:, :])
    Ttop = cfg.dx / (0.5 * h[0, :] / kv[0, :])       # drained surface
    return Th, Tv, Ttop


def assemble(cfg, Th, Tv, Ttop):
    nz, nx = cfg.nz, cfg.nx
    idx = np.arange(nz * nx).reshape(nz, nx)
    diag = np.zeros((nz, nx))
    diag[:, :-1] += Th[:, :-1]; diag[:, 1:] += Th[:, :-1]
    diag[:-1, :] += Tv[:-1, :]; diag[1:, :] += Tv[:-1, :]
    diag[0, :] += Ttop
    r = [idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
    c = [idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]
    v = [diag.ravel(), -Th[:, :-1].ravel(), -Th[:, :-1].ravel(), -Tv[:-1, :].ravel(), -Tv[:-1, :].ravel()]
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(nz * nx,) * 2)


def solve_nl(cfg: Config, case, P=NLParams, return_stats=False):
    """case: log_k_eff (ln k0 field incl. smear, m/day), drain mask, q (nt,), Cc (scalar)."""
    Cc = case["Cc"]
    s0, e0, hs = initial_state(cfg, Cc, P)
    drain = case["drain"].ravel()
    q = np.concatenate([[0.0], case["q"]])
    u = np.zeros(cfg.nz * cfg.nx)
    e_n = e0.copy()
    U = np.empty((cfg.nt, cfg.nz, cfg.nx)); S = np.empty((cfg.nt, cfg.nx))
    iters = []
    for n in range(cfg.nt):
        sig_n = s0 + q[n] - u.reshape(cfg.nz, cfg.nx)
        u_it = u.copy()
        for it in range(P.max_iter):
            sig = s0 + q[n + 1] - u_it.reshape(cfg.nz, cfg.nx)
            e_new = void_ratio(sig, s0, e0, Cc)
            dsig = sig - sig_n
            # secant compressibility a_v = -(de/dsigma'), tangent where dsigma' ~ 0
            a_tan = Cc / (np.log(10) * np.maximum(sig, 1e-3))
            a_sec = np.where(np.abs(dsig) > 1e-6, (e_n - e_new) / np.where(np.abs(dsig) > 1e-6, dsig, 1.0), a_tan)
            h = hs * (1.0 + 0.5 * (e_n + e_new))          # mid-step geometry
            Th, Tv, Ttop = transmissibilities(cfg, case["log_k_eff"], 0.5 * (e_n + e_new), e0, h, P)
            Cm = (hs * cfg.dx * a_sec / cfg.dt).ravel()
            # Cm * (q^{n+1} - u^{n+1} - (q^n - u^n)) = -(A u^{n+1})
            A = assemble(cfg, Th, Tv, Ttop) + sp.diags(Cm)
            rhs = Cm * (q[n + 1] - q[n] + u)
            A = A.tolil()
            for i in np.nonzero(drain)[0]:
                A.rows[i] = [i]; A.data[i] = [1.0]
            rhs[drain] = 0.0
            u_new = spla.spsolve(A.tocsc(), rhs)
            done = np.abs(u_new - u_it).max() < P.tol
            u_it = u_new
            if done:
                break
        iters.append(it + 1)
        u = u_it
        sig = s0 + q[n + 1] - u.reshape(cfg.nz, cfg.nx)
        e_n = void_ratio(sig, s0, e0, Cc)
        U[n] = u.reshape(cfg.nz, cfg.nx)
        S[n] = 1000.0 * (cfg.dz - hs * (1.0 + e_n)).sum(0)   # settlement = initial - current height
    if return_stats:
        return U, S, dict(mean_picard=float(np.mean(iters)), max_picard=int(np.max(iters)))
    return U, S
