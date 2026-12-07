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
