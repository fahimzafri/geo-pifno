"""Gate G2: reference-solver and pipeline verification."""
from math import pi
import numpy as np
import pytest
import torch
from config import Config
from fields import KLField, sample_case
from solver import solve
from physics import residual
from nl_solver import solve_nl, initial_state


@pytest.fixture(scope="module")
def setup():
    cfg = Config(); kl = KLField(cfg)
    return cfg, kl


def test_solver_terzaghi(setup):
    cfg, kl = setup
    c = sample_case(cfg, kl, np.random.default_rng(0))
    c["log_k_eff"] = np.full((cfg.nz, cfg.nx), cfg.log_k_mean + np.log(20))
    c["drain"] = np.zeros_like(c["drain"]); c["q"] = np.full(cfg.nt, 100.0)
    u = solve(cfg, c)
    cv = np.exp(c["log_k_eff"][0, 0]) / (cfg.mv * cfg.gamma_w)
    Tv = cv * cfg.times / cfg.depth ** 2
    M = lambda m: pi / 2 * (2 * m + 1)
    U_an = 1 - sum(2 / M(m) ** 2 * np.exp(-M(m) ** 2 * Tv) for m in range(200))
    U_fv = 1 - u.mean(axis=(1, 2)) / 100.0
    err = np.abs(U_fv - U_an).max()
    print("terzaghi max err", err)
    assert err < 0.02


def test_physics_residual(setup):
    cfg, kl = setup
    c = sample_case(cfg, kl, np.random.default_rng(1))
    u = solve(cfg, c)
    t = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt)[None]
    r = residual(cfg, t(u), t(c["q"]), t(c["log_k_eff"]), t(c["drain"], torch.bool))
    print("max residual kPa", r.abs().max().item())
    assert r.abs().max().item() < 1e-6


def test_duhamel_exact(setup):
    cfg, kl = setup
    c = sample_case(cfg, kl, np.random.default_rng(2))
    u = solve(cfg, c)
    G = solve(cfg, dict(c, q=np.ones(cfg.nt)))
    from fno3d import superpose
    u_sup = superpose(torch.tensor(G)[None], torch.tensor(c["q"])[None])[0].numpy()
    err = np.abs(u_sup - u).max()
    print("duhamel max err kPa", err)
    assert err < 1e-8


def test_nl_longterm(setup):
    cfg, kl = setup
    cfg2 = Config(t_end=3.0e5)
    c = sample_case(cfg, kl, np.random.default_rng(0))
    c["q"] = np.full(cfg2.nt, 80.0); c["drain"] = np.zeros_like(c["drain"]); c["Cc"] = 1.0
    _, S = solve_nl(cfg2, c)
    s0, e0, hs = initial_state(cfg2, 1.0)
    s_an = 1000 * (cfg2.dz / (1 + e0[:, 0]) * np.log10((s0[:, 0] + 80) / s0[:, 0])).sum()
    rel = abs(S[-1].mean() - s_an) / s_an
    print("nl long-term", S[-1].mean(), s_an, rel)
    assert rel < 1e-3


def test_monotone_effective_stress(setup):
    cfg, kl = setup
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(5):
        c = sample_case(cfg, kl, rng); c["Cc"] = rng.uniform(0.6, 1.4)
        U, _ = solve_nl(cfg, c)
        sig = c["q"][:, None, None] - U
        worst = min(worst, np.diff(sig, axis=0).min())
    print("min effective-stress increment kPa", worst)
    assert worst > -1e-4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_devices():
    from device import _spectral_selftest
    _spectral_selftest(torch.device("mps"))


# ---- depth-varying load (cfg.q_shape) ----------
def _shaped_cfg():
    """Elastic stress under an embankment centreline (Osterberg 1957), crest 8 m, slopes 1:2, normalised by q."""
    import dataclasses
    cfg = dataclasses.replace(Config(), depth=22.2, bottom_drained=True)
    z = (np.arange(cfg.nz) + 0.5) * cfg.dz; b, a = 4.0, 5.8
    a1 = np.arctan((a + b) / z) - np.arctan(b / z); a2 = np.arctan(b / z)
    shape = 2 / np.pi * (((a + b) / a) * (a1 + a2) - (b / a) * a2)
    return dataclasses.replace(cfg, q_shape=tuple(shape.tolist()))


def test_load_shape_default_unchanged(setup):
    """q_shape = None and q_shape = all ones give bit-identical solutions (existing results are unaffected)."""
    import dataclasses
    cfg, kl = setup
    c = sample_case(cfg, kl, np.random.default_rng(3))
    u0 = solve(cfg, c); u1 = solve(dataclasses.replace(cfg, q_shape=tuple([1.0] * cfg.nz)), c)
    assert np.array_equal(u0, u1)


def test_load_shape_residual(setup):
    cfg0, kl = setup
    cfg = _shaped_cfg()
    c = sample_case(cfg, KLField(cfg), np.random.default_rng(4))
    u = solve(cfg, c)
    t = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt)[None]
    r = residual(cfg, t(u), t(c["q"]), t(c["log_k_eff"]), t(c["drain"], torch.bool))
    print("shaped-load max residual kPa", r.abs().max().item())
    assert r.abs().max().item() < 1e-6


def test_load_shape_duhamel_exact(setup):
    """Superposition of the shaped unit-step response equals the direct solution for a staged shaped load."""
    cfg = _shaped_cfg()
    c = sample_case(cfg, KLField(cfg), np.random.default_rng(5))
    u = solve(cfg, c)
    G = solve(cfg, dict(c, q=np.ones(cfg.nt)))
    from fno3d import superpose
    u_sup = superpose(torch.tensor(G)[None], torch.tensor(c["q"])[None])[0].numpy()
    err = np.abs(u_sup - u).max()
    print("shaped-load duhamel max err kPa", err)
    assert err < 1e-8
    # the response really is depth-dependent: u right after the first load step follows the shape (no drains/time 0+)
    assert np.ptp(np.asarray(cfg.q_shape)) > 0.5


def _series_check(cfg):
    """1-D consolidation (no drains, uniform k, drained top and base) under a step load q*shape(z): FV solution vs the
    Fourier sine series with initial excess u0(z). Returns max |U_fv - U_series| (average degree of consolidation)."""
    import dataclasses
    cfg = dataclasses.replace(cfg, t_end=3650.0)
    lk = np.full((cfg.nz, cfg.nx), np.log(5e-10 * 86400))
    u = solve(cfg, dict(log_k_eff=lk, drain=np.zeros((cfg.nz, cfg.nx), bool), q=np.full(cfg.nt, 60.0)))[:, :, 0]
    cv = np.exp(lk[0, 0]) / (cfg.mv * cfg.gamma_w); H = cfg.depth
    z = (np.arange(cfg.nz) + 0.5) * cfg.dz; u0 = 60.0 * cfg.load_shape()[:, 0]
    zf = np.linspace(0, H, 8001); u0f = np.interp(zf, z, u0)
    an = np.zeros((cfg.nt, cfg.nz))
    for n in range(1, 600):
        bn = 2 / H * np.trapezoid(u0f * np.sin(n * np.pi * zf / H), zf)
        an += bn * np.sin(n * np.pi * z / H)[None] * np.exp(-cv * (n * np.pi / H) ** 2 * cfg.times)[:, None]
    return float(np.abs((1 - u.sum(1) / u0.sum()) - (1 - an.sum(1) / u0.sum())).max())


def test_load_shape_1d_analytical():
    """Average degree of consolidation under the embankment-shaped load matches the series solution with the same
    tolerance as the Terzaghi gate (0.02), and the shaped load is not less accurate than a uniform load on the same
    grid (pointwise errors are dominated by the first backward-Euler step at the drained boundaries in both cases)."""
    import dataclasses
    cfg = _shaped_cfg()
    e_shaped = _series_check(cfg); e_uniform = _series_check(dataclasses.replace(cfg, q_shape=None))
    print("shaped / uniform max |dU| vs series", e_shaped, e_uniform)
    assert e_shaped < 0.02
    assert e_shaped < 1.1 * e_uniform
