"""Shared MCMC kernels and convergence diagnostics for the back-analyses.

Prior: xi ~ N(0, I) (whitened KL coefficients, possibly with extra latent coordinates). Target: exp(-Phi(xi) - |xi|^2/2).

blocked_pcn: likelihood-informed blocking (in the spirit of Cui et al. 2016, DILI). The r informed directions V_r
(eigenvectors of J^T J at the mode with eigenvalue > eig_min) are updated by adaptive random-walk Metropolis
(Haario et al. 2001) on the full posterior; the complement is updated by pCN restricted to the complement subspace,
which is reversible w.r.t. the prior there, so it is accepted on the likelihood ratio alone. All adaptation stops at the
end of burn-in, after which every kernel is fixed (valid MCMC). Gradient-free, so it also runs with the solver.

python mcmc.py   # self-test on a linear-Gaussian problem with a known posterior
"""
import os
import time

import numpy as np
import torch


def save_atomic(obj, path):
    """torch.save to path via a temp file + rename, so a crash never leaves a half-written checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp); os.replace(tmp, path)


def _rank_normal(x):
    from scipy.stats import norm, rankdata
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def rhat_ess(x):
    """Rank-normalised split-R-hat and bulk ESS (Vehtari et al. 2021) of draws x: (n_draws, n_chains)."""
    n = x.shape[0] // 2
    y = _rank_normal(np.concatenate([x[:n], x[n:2 * n]], 1))
    m = y.shape[1]; cm = y.mean(0); W = y.var(0, ddof=1).mean(); B = n * cm.var(ddof=1)
    var_plus = (n - 1) / n * W + B / n
    rhat = float(np.sqrt(var_plus / W)) if W > 0 else float("nan")
    yc = y - cm
    f = np.fft.rfft(yc, 2 * n, axis=0); acov = np.fft.irfft(f * np.conj(f), axis=0)[:n] / n
    rho = 1 - (W - acov.mean(1)) / var_plus
    rho[0] = 1.0
    t, s_prev, k = 0.0, np.inf, 0
    while k + 1 < n:
        p = rho[k] + rho[k + 1]
        if p < 0:
            break
        p = min(p, s_prev); t += p; s_prev = p; k += 2
    tau = -1 + 2 * t
    return rhat, float(m * n / max(tau, 1e-12))


def informed_basis(J, eig_min=1.0, r_max=None):
    """Eigen-decomposition of J^T J; returns (V_r, V_c, eigenvalues sorted descending)."""
    ev, V = np.linalg.eigh(J.T @ J)
    o = np.argsort(ev)[::-1]; ev, V = ev[o], V[:, o]
    r = int((ev > eig_min).sum())
    if r_max:
        r = min(r, r_max)
    r = max(r, 1)
    return V[:, :r], V[:, r:], ev


@torch.no_grad()
def blocked_pcn(nll, x0, Vr, Vc, iters, burn, thin=10, seed=0, target_acc_r=0.25, target_acc_c=0.30,
                callback=None, ckpt_path=None, ckpt_every=60.0):
    """nll: (C, d) -> (C,) negative log-likelihood. x0: (C, d) starting points. Vr: (d, r), Vc: (d, d - r).
    ckpt_path: the full sampler state (chains, adaptation, draws, RNG) is saved there every ckpt_every seconds and
    reloaded on start if present and compatible, so a killed run continues exactly where it stopped.
    Returns dict(chains (n_draws, C, d), phi (n_draws, C), acc_r, acc_c, beta_c, cov_r, scale_r, resumed_at, elapsed)."""
    g = torch.Generator().manual_seed(seed)
    Vr = torch.as_tensor(Vr, dtype=torch.float64); Vc = torch.as_tensor(Vc, dtype=torch.float64)
    x = torch.as_tensor(x0, dtype=torch.float64).clone(); C, d = x.shape; r = Vr.shape[1]
    meta = dict(C=C, d=d, r=r, iters=iters, burn=burn, thin=thin, seed=seed)
    start, resumed_at, elapsed0 = 0, None, 0.0
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, weights_only=False)
        if st.get("meta") == meta:
            x, phi, beta, cov, scale = st["x"], st["phi"], st["beta"], st["cov"], st["scale"]
            hist_r, acc_r_h, acc_c_h, samples, phis = st["hist_r"], st["acc_r_h"], st["acc_c_h"], st["samples"], st["phis"]
            g.set_state(st["rng"]); start = resumed_at = st["it"] + 1; elapsed0 = st.get("elapsed", 0.0)
            print(f"  resumed sampler from {ckpt_path} at iteration {start}/{iters}", flush=True)
    if start == 0:
        phi = nll(x.float()).double()
        beta = torch.full((C,), 0.5, dtype=torch.float64)
        # informed block: start from the prior-free Laplace guess of unit scale; covariance adapted from pooled draws
        cov = torch.eye(r, dtype=torch.float64) * 0.05; scale = torch.full((C,), 2.38 ** 2 / r, dtype=torch.float64)
        hist_r = []; acc_r_h, acc_c_h, samples, phis = [], [], [], []
    adapt_every = 50
    t_start = time.time(); t_last = t_start
    for it in range(start, iters):
        # --- informed block: RWM on a = Vr^T x, full posterior ratio
        Lr = torch.linalg.cholesky(cov + 1e-10 * torch.eye(r, dtype=torch.float64))
        da = torch.sqrt(scale)[:, None] * (torch.randn(C, r, generator=g, dtype=torch.float64) @ Lr.T)
        prop = x + da @ Vr.T
        php = nll(prop.float()).double()
        la = (phi + 0.5 * (x ** 2).sum(1)) - (php + 0.5 * (prop ** 2).sum(1))
        acc = torch.rand(C, generator=g, dtype=torch.float64).log() < la
        x[acc] = prop[acc]; phi[acc] = php[acc]; acc_r_h.append(acc.double().mean().item())
        if it < burn:
            scale = torch.clamp(scale * torch.exp(0.05 * (acc.double() - target_acc_r)), 1e-4, 50.0)
            if it >= burn // 5:
                hist_r.append((x @ Vr).clone())
            if it >= burn // 5 and (it + 1) % adapt_every == 0 and len(hist_r) > 2 * r:
                H = torch.cat(hist_r[-max(len(hist_r) // 2, 1):])
                cov = torch.cov(H.T) + 1e-8 * torch.eye(r, dtype=torch.float64)
        # --- complement block: pCN in span(Vc), likelihood ratio only
        c = x @ Vc
        cp = torch.sqrt(1 - beta[:, None] ** 2) * c + beta[:, None] * torch.randn(C, Vc.shape[1], generator=g, dtype=torch.float64)
        prop = x + (cp - c) @ Vc.T
        php = nll(prop.float()).double()
        acc = torch.rand(C, generator=g, dtype=torch.float64).log() < (phi - php)
        x[acc] = prop[acc]; phi[acc] = php[acc]; acc_c_h.append(acc.double().mean().item())
        if it < burn:
            beta = torch.clamp(beta * torch.exp(0.05 * (acc.double() - target_acc_c)), 0.01, 1.0)
        elif (it - burn) % thin == 0:
            samples.append(x.float().clone()); phis.append(phi.float().clone())
        if callback:
            callback(it)
        if ckpt_path and (time.time() - t_last >= ckpt_every or it == iters - 1):
            save_atomic(dict(meta=meta, it=it, x=x, phi=phi, beta=beta, cov=cov, scale=scale, hist_r=hist_r,
                             acc_r_h=acc_r_h, acc_c_h=acc_c_h, samples=samples, phis=phis, rng=g.get_state(),
                             elapsed=elapsed0 + time.time() - t_start), ckpt_path)
            t_last = time.time()
    return dict(chains=torch.stack(samples), phi=torch.stack(phis),
                acc_r=float(np.mean(acc_r_h[burn:])), acc_c=float(np.mean(acc_c_h[burn:])),
                beta_c=beta.float(), cov_r=cov.float(), scale_r=scale.float(), resumed_at=resumed_at,
                elapsed=elapsed0 + time.time() - t_start)


def precond_hmc(nll_grad, x0, Lc, iters, burn, n_leap=1, thin=10, seed=0, target_acc=None, callback=None,
                ckpt_path=None, ckpt_every=60.0):
    """Preconditioned Hamiltonian Monte Carlo on exp(-Phi(x) - |x|^2/2), batched over C chains.
    nll_grad: x (C, d) float64 -> (Phi (C,), dPhi/dx (C, d)), both float64 on the CPU.
    Lc: (d, d) with Sigma = Lc Lc^T (Laplace covariance at the mode); kinetic energy p^T Sigma p / 2, p ~ N(0, Sigma^-1).
    n_leap = 1 is exactly preconditioned MALA (step h = eps^2). Step size eps adapted per chain (Robbins-Monro on
    log eps toward target_acc: 0.574 for MALA, 0.70 for HMC) during burn-in only; n_leap jittered in [ceil(n/2), n].
    Returns dict(chains (n_draws, C, d) float32, phi, acc, eps, resumed_at, elapsed, n_grad)."""
    g = torch.Generator().manual_seed(seed)
    Lc = torch.as_tensor(Lc, dtype=torch.float64); d = Lc.shape[0]
    Sig = Lc @ Lc.T; Lh = torch.linalg.cholesky(torch.linalg.inv(Sig))     # Sigma^-1 = Lh Lh^T
    target_acc = target_acc or (0.574 if n_leap == 1 else 0.70)
    x = torch.as_tensor(x0, dtype=torch.float64).clone(); C = x.shape[0]
    meta = dict(kind="hmc", C=C, d=d, iters=iters, burn=burn, thin=thin, seed=seed, n_leap=n_leap)
    start, resumed_at, elapsed0, n_grad = 0, None, 0.0, 0
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, weights_only=False)
        if st.get("meta") == meta:
            x, phi, gr, log_eps, acc_h, samples, phis = (st[k] for k in ("x", "phi", "gr", "log_eps", "acc_h", "samples", "phis"))
            g.set_state(st["rng"]); start = resumed_at = st["it"] + 1; elapsed0 = st["elapsed"]; n_grad = st["n_grad"]
            print(f"  resumed HMC from {ckpt_path} at iteration {start}/{iters}", flush=True)
    if start == 0:
        phi, gr = nll_grad(x); n_grad += 1
        log_eps = torch.full((C,), float(np.log(1.0 / d ** 0.25)), dtype=torch.float64)   # MALA scaling ~ d^(-1/4)
        acc_h, samples, phis = [], [], []
    t_start = time.time(); t_last = t_start
    for it in range(start, iters):
        eps = log_eps.exp()[:, None]
        L = n_leap if n_leap == 1 else int(torch.randint((n_leap + 1) // 2, n_leap + 1, (1,), generator=g))
        p = torch.randn(C, d, generator=g, dtype=torch.float64) @ Lh.T
        H0 = phi + 0.5 * (x ** 2).sum(1) + 0.5 * ((p @ Sig) * p).sum(1)
        xn, pn, gn, phn = x.clone(), p.clone(), gr + x, phi
        pn = pn - 0.5 * eps * gn                                            # grad U = dPhi + x
        for l in range(L):
            xn = xn + eps * (pn @ Sig)
            phn, gphi = nll_grad(xn); n_grad += 1; gn = gphi + xn
            if l < L - 1:
                pn = pn - eps * gn
        pn = pn - 0.5 * eps * gn
        H1 = phn + 0.5 * (xn ** 2).sum(1) + 0.5 * ((pn @ Sig) * pn).sum(1)
        la = (H0 - H1).nan_to_num(nan=-np.inf)
        acc = torch.rand(C, generator=g, dtype=torch.float64).log() < la
        x[acc] = xn[acc]; phi[acc] = phn[acc]; gr[acc] = (gn - xn)[acc]
        acc_h.append(acc.double().mean().item())
        if it < burn:
            a_ = torch.clamp(la, max=0.0).exp()
            log_eps = torch.clamp(log_eps + 0.05 * (a_ - target_acc), np.log(1e-4), np.log(5.0))
        elif (it - burn) % thin == 0:
            samples.append(x.float().clone()); phis.append(phi.float().clone())
        if callback:
            callback(it)
        if ckpt_path and (time.time() - t_last >= ckpt_every or it == iters - 1):
            save_atomic(dict(meta=meta, it=it, x=x, phi=phi, gr=gr, log_eps=log_eps, acc_h=acc_h, samples=samples, phis=phis,
                             rng=g.get_state(), elapsed=elapsed0 + time.time() - t_start, n_grad=n_grad), ckpt_path)
            t_last = time.time()
    return dict(chains=torch.stack(samples), phi=torch.stack(phis), acc=float(np.mean(acc_h[burn:])),
                eps=log_eps.exp().float(), resumed_at=resumed_at, elapsed=elapsed0 + time.time() - t_start, n_grad=n_grad)


def _selftest_hmc():
    """Same linear-Gaussian problem; MALA (n_leap=1) and HMC (n_leap=8) with the exact posterior as preconditioner."""
    rng = np.random.default_rng(1); d, n = 64, 60
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sv = np.r_[np.array([30, 20, 15, 10, 7, 5, 3, 2.0]), np.full(4, 0.5), np.zeros(d - 12)]
    A = np.linalg.qr(rng.standard_normal((n, n)))[0][:, :12] @ np.diag(sv[:12]) @ U[:, :12].T
    x_true = rng.standard_normal(d); y = A @ x_true + rng.standard_normal(n)
    P = A.T @ A + np.eye(d); Sig = np.linalg.inv(P); mu = Sig @ A.T @ y
    At = torch.tensor(A); yt = torch.tensor(y)
    def nll_grad(x):
        r = x @ At.T - yt
        return 0.5 * (r ** 2).sum(1), r @ At
    for nl in (1, 8):
        x0 = torch.tensor(mu + 1.5 * rng.standard_normal((16, d)) @ np.linalg.cholesky(Sig).T)
        out = precond_hmc(nll_grad, x0, np.linalg.cholesky(Sig), iters=3000, burn=1000, n_leap=nl, thin=5)
        X = out["chains"].reshape(-1, d).double().numpy()
        e_mu = np.abs(X.mean(0) - mu).max() / np.sqrt(np.diag(Sig)).min(); sd = np.sqrt(X.var(0) / np.diag(Sig))
        rh = [rhat_ess(out["chains"][:, :, j].numpy()) for j in range(d)]
        print(f"n_leap {nl}: acc {out['acc']:.2f}, |mean err|/sd {e_mu:.3f}, sd ratio {sd.min():.3f}-{sd.max():.3f}, "
              f"R-hat max {max(v[0] for v in rh):.3f}, ESS min {min(v[1] for v in rh):.0f}/{X.shape[0]}, grads {out['n_grad']}")


def _selftest():
    """Linear-Gaussian: Phi = |A x - y|^2 / 2, A with 8 strong and some weak directions, d = 64."""
    rng = np.random.default_rng(1); d, n = 64, 60
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sv = np.r_[np.array([30, 20, 15, 10, 7, 5, 3, 2.0]), np.full(4, 0.5), np.zeros(d - 12)]
    A = np.linalg.qr(rng.standard_normal((n, n)))[0][:, :12] @ np.diag(sv[:12]) @ U[:, :12].T
    x_true = rng.standard_normal(d); y = A @ x_true + rng.standard_normal(n)
    P = A.T @ A + np.eye(d); Sig = np.linalg.inv(P); mu = Sig @ A.T @ y
    At = torch.tensor(A, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    nll = lambda x: 0.5 * ((x @ At.T - yt) ** 2).sum(1)
    Vr, Vc, ev = informed_basis(A, eig_min=1.0)
    out = blocked_pcn(nll, torch.tensor(mu + 1.5 * rng.standard_normal((16, d)) @ np.linalg.cholesky(Sig).T),
                      Vr, Vc, iters=4000, burn=1500, thin=5)
    X = out["chains"].reshape(-1, d).double().numpy()
    e_mu = np.abs(X.mean(0) - mu).max() / np.sqrt(np.diag(Sig)).min()
    sd_ratio = np.sqrt(X.var(0) / np.diag(Sig))
    rh = [rhat_ess(out["chains"][:, :, j].numpy()) for j in range(d)]
    print(f"r = {Vr.shape[1]}, acc_r {out['acc_r']:.2f}, acc_c {out['acc_c']:.2f}")
    print(f"max |mean error| / min posterior sd = {e_mu:.3f}")
    print(f"posterior sd ratio (sampled/exact): min {sd_ratio.min():.3f} max {sd_ratio.max():.3f}")
    print(f"R-hat max {max(v[0] for v in rh):.3f}, ESS min {min(v[1] for v in rh):.0f} of {X.shape[0]} draws")


if __name__ == "__main__":
    import sys
    _selftest_hmc() if "hmc" in sys.argv else _selftest()
