"""Random permeability fields (Karhunen-Loeve), PVD layouts with smear, and staged load histories."""
import numpy as np
from config import Config


class KLField:
    """Anisotropic Gaussian random field for ln k on the cell-centred grid.

    Uses a separable squared-exponential-type (Markov) covariance and a truncated
    Karhunen-Loeve expansion, so a field is defined by n_kl standard-normal
    coefficients xi. This low-dimensional parametrisation is what the Bayesian
    back-analysis (inverse.py) samples over.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        X, Z = cfg.grid()
        pts = np.stack([X.ravel(), Z.ravel()], axis=1)
        dxm = np.abs(pts[:, None, 0] - pts[None, :, 0])
        dzm = np.abs(pts[:, None, 1] - pts[None, :, 1])
        # Markov (exponential) correlation, common in geotechnical random fields
        C = np.exp(-2.0 * dxm / cfg.theta_h - 2.0 * dzm / cfg.theta_v)
        lam, phi = np.linalg.eigh(C)
        idx = np.argsort(lam)[::-1][: cfg.n_kl]
        self.lam = np.clip(lam[idx], 0, None)
        self.phi = phi[:, idx]
        self.energy = self.lam.sum() / np.trace(C)

    def sample_xi(self, rng, n=None):
        shape = (self.cfg.n_kl,) if n is None else (n, self.cfg.n_kl)
        return rng.standard_normal(shape)

    def log_k(self, xi):
        """ln k (k in m/day), shape (nz, nx) or (n, nz, nx)."""
        cfg = self.cfg
        g = (np.atleast_2d(xi) * np.sqrt(self.lam)) @ self.phi.T
        g = cfg.log_k_mean + cfg.log_k_std * g
        g = g.reshape(-1, cfg.nz, cfg.nx)
        return g[0] if np.ndim(xi) == 1 else g


def drain_layout(cfg: Config, spacing, depth_frac):
    """Binary masks for drain cells and the adjacent smear-zone cells."""
    X, Z = cfg.grid()
    drain = np.zeros((cfg.nz, cfg.nx), dtype=bool)
    xs = np.arange(spacing / 2.0, cfg.width, spacing)
    cols = np.unique(np.clip(np.round(xs / cfg.dx - 0.5).astype(int), 0, cfg.nx - 1))
    rows = Z[:, 0] <= depth_frac * cfg.depth
    for c in cols:
        drain[rows, c] = True
    smear = np.zeros_like(drain)
    smear[:, 1:] |= drain[:, :-1]
    smear[:, :-1] |= drain[:, 1:]
    smear &= ~drain
    return drain, smear


def staged_load(cfg: Config, rng):
    """Piecewise-linear staged embankment load q(t) in kPa at the output times.

    Each stage = a construction ramp followed by a waiting (consolidation) period.
    """
    n_st = rng.integers(cfg.n_stages_range[0], cfg.n_stages_range[1] + 1)
    q_tot = rng.uniform(*cfg.q_total_range)
    frac = rng.dirichlet(np.ones(n_st))
    t_knots, q_knots, t, q = [0.0], [0.0], 0.0, 0.0
    t_avail = 0.7 * cfg.t_end
    for i in range(n_st):
        ramp = rng.uniform(5.0, 30.0)
        wait = rng.uniform(10.0, t_avail / n_st)
        t += ramp; q += frac[i] * q_tot
        t_knots.append(t); q_knots.append(q)
        if i < n_st - 1:
            t += wait
            t_knots.append(t); q_knots.append(q)
    t_knots.append(cfg.t_end + 1.0); q_knots.append(q)
    return np.interp(cfg.times, t_knots, q_knots)


def sample_case(cfg: Config, kl: KLField, rng, xi=None):
    """One random problem instance (all inputs to the forward model)."""
    xi = kl.sample_xi(rng) if xi is None else xi
    spacing = rng.uniform(*cfg.drain_spacing_range)
    depth_frac = rng.uniform(*cfg.drain_depth_frac_range)
    smear_ratio = rng.uniform(*cfg.smear_ratio_range)
    drain, smear = drain_layout(cfg, spacing, depth_frac)
    log_k = kl.log_k(xi)
    log_k_eff = log_k + np.log(smear_ratio) * smear
    q = staged_load(cfg, rng)
    return dict(xi=xi, log_k=log_k, log_k_eff=log_k_eff, drain=drain, smear=smear,
                spacing=spacing, depth_frac=depth_frac, smear_ratio=smear_ratio, q=q)
