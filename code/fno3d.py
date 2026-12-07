"""Space-time (3-D) Fourier neural operator for consolidation.

Two modes
---------
"duhamel" (linear problems): the operator learns the UNIT-STEP response G(x, z, tau) of the
    pore pressure to a unit load increment, for a given k field and drain layout. Any staged load
    history follows exactly from discrete Duhamel superposition,
        u^n = sum_j dq_j * G^{n-j+1},
    so the load schedule never has to be learned. G is built as exp(-cumsum(softplus(h))) along
    tau, so 0 < G <= 1 and G is strictly decreasing in time. Settlement under a non-decreasing
    load is then guaranteed to be monotone (no rebound), matching the maximum principle.

"general" (nonlinear problems, where superposition fails): the load history q(t) is an input
    channel on the space-time grid and the network outputs u(x, z, t) directly.

"monotone" (nonlinear problems, recommended): same inputs as "general", but the network outputs
    non-negative effective-stress increments, u = q - cumsum(softplus(h)) * sigma_step. Under a
    non-decreasing load, effective stress then never decreases anywhere, so settlement cannot
    rebound (true of the nonlinear solver's data: smallest increment -5e-6 kPa).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv3d(nn.Module):
    def __init__(self, cin, cout, m1, m2, m3):
        super().__init__()
        self.m = (m1, m2, m3)
        s = 1.0 / (cin * cout)
        self.w = nn.ParameterList([nn.Parameter(s * torch.randn(cin, cout, m1, m2, m3, dtype=torch.cfloat))
                                   for _ in range(4)])

    def forward(self, x):
        B, _, D1, D2, D3 = x.shape
        m1, m2, m3 = min(self.m[0], D1 // 2), min(self.m[1], D2 // 2), min(self.m[2], D3 // 2 + 1)
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out = torch.zeros(B, self.w[0].shape[1], D1, D2, D3 // 2 + 1, dtype=torch.cfloat, device=x.device)
        mul = lambda a, w: torch.einsum("bixyz,ioxyz->boxyz", a, w[:, :, :m1, :m2, :m3])
        out[:, :, :m1, :m2, :m3] = mul(xf[:, :, :m1, :m2, :m3], self.w[0])
        out[:, :, -m1:, :m2, :m3] = mul(xf[:, :, -m1:, :m2, :m3], self.w[1])
        out[:, :, :m1, -m2:, :m3] = mul(xf[:, :, :m1, -m2:, :m3], self.w[2])
        out[:, :, -m1:, -m2:, :m3] = mul(xf[:, :, -m1:, -m2:, :m3], self.w[3])
        return torch.fft.irfftn(out, s=(D1, D2, D3), dim=(-3, -2, -1))


class FNO3d(nn.Module):
    """Grid layout (B, C, nz, nx, nt)."""

    def __init__(self, in_ch, width=16, modes=(8, 12, 8), n_layers=4, pad=(4, 6, 8)):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv3d(in_ch, width, 1)
        self.spec = nn.ModuleList([SpectralConv3d(width, width, *modes) for _ in range(n_layers)])
        self.skip = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv3d(width, 64, 1), nn.GELU(), nn.Conv3d(64, 1, 1))

    def forward(self, x):
        pz, px, pt = self.pad
        x = F.pad(self.lift(x), [0, pt, 0, px, 0, pz])
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + w(x)
            if i < len(self.spec) - 1:
                x = F.gelu(x)
        x = x[:, :, : x.shape[2] - pz, : x.shape[3] - px, : x.shape[4] - pt]
        return self.proj(x)[:, 0]          # (B, nz, nx, nt)


class DeepONetG(nn.Module):
    """DeepONet backbone with the same interface as FNO2d: input channels (B, C, nz, nx) -> (B, nt, nz, nx).
    Branch: CNN encoder of the (ln k, drain) channels -> p coefficients; trunk: MLP of normalised (x, z, t)."""

    def __init__(self, nt, p=128, tw=128, nz=32, nx=64):
        super().__init__()
        self.nt, self.p = nt, p
        self.enc = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten())
        self.branch = nn.Sequential(nn.Linear(64 * 32, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, p))
        self.trunk = nn.Sequential(nn.Linear(3, tw), nn.Tanh(), nn.Linear(tw, tw), nn.Tanh(), nn.Linear(tw, tw), nn.Tanh(),
                                   nn.Linear(tw, p))
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, x, drain):
        B, _, nz, nx = x.shape; dv = x.device
        t, z, xx = torch.meshgrid(torch.linspace(0, 1, self.nt, device=dv), torch.linspace(0, 1, nz, device=dv),
                                  torch.linspace(0, 1, nx, device=dv), indexing="ij")
        tr = self.trunk(torch.stack([xx, z, t], -1).reshape(-1, 3))
        br = self.branch(self.enc(x[:, :2]))
        return ((br @ tr.T + self.b0).reshape(B, self.nt, nz, nx)) * (~drain).unsqueeze(1)


class SpaceTimeOperator(nn.Module):
    def __init__(self, nt, mode="duhamel", width=16, modes=(8, 12, 8), q_scale=100.0, backbone="fno3d", n_extra=0, p=128, tw=128):
        """backbone "fno3d": spectral convolution in (z, x, t), best accuracy, needs a GPU.
        backbone "fno2d": spectral convolution in (z, x) with the nt time levels as output
        channels; about 30x cheaper, used for CPU pilots. modes = (m_z, m_x[, m_t])."""
        super().__init__()
        self.nt, self.mode, self.q_scale, self.backbone, self.n_extra = nt, mode, q_scale, backbone, n_extra
        if backbone == "fno3d":
            self.net = FNO3d((5 if mode == "duhamel" else 6) + n_extra, width, modes)
        elif backbone == "deeponet":
            assert mode == "duhamel" and n_extra == 0, "DeepONet backbone implemented for the Duhamel (linear) operator"
            self.net = DeepONetG(nt, p=p, tw=tw)
        else:
            from fno import FNO2d
            self.net = FNO2d((4 if mode == "duhamel" else 4 + nt) + n_extra, nt, width=width, modes=tuple(modes[:2]))
        self.bias = nn.Parameter(torch.tensor(-3.0))   # initial decay rate ~ softplus(-3) per step
        self.sigma_step = q_scale / 10.0              # kPa per unit softplus output (monotone mode)

    def _raw(self, log_k_n, drain, q=None, extra=None):
        """Network output arranged as (B, nt, nz, nx)."""
        if self.backbone == "fno3d":
            return self.net(self._inputs(log_k_n, drain, q, extra)).permute(0, 3, 1, 2)
        B, nz, nx = log_k_n.shape
        dv = log_k_n.device
        zz, xx = torch.meshgrid(torch.linspace(0, 1, nz, device=dv), torch.linspace(0, 1, nx, device=dv), indexing="ij")
        ch = [log_k_n[:, None], drain.float()[:, None], xx.expand(B, 1, nz, nx), zz.expand(B, 1, nz, nx)]
        if q is not None:
            ch.append((q / self.q_scale)[..., None, None].expand(B, self.nt, nz, nx))
        if extra is not None:
            ch.append(extra[..., None, None].expand(B, extra.shape[1], nz, nx))
        return self.net(torch.cat(ch, 1), drain)

    def _inputs(self, log_k_n, drain, q=None, extra=None):
        B, nz, nx = log_k_n.shape
        nt = self.nt
        dv = log_k_n.device
        zz, xx, tt = torch.meshgrid(torch.linspace(0, 1, nz, device=dv), torch.linspace(0, 1, nx, device=dv),
                                    torch.linspace(0, 1, nt, device=dv), indexing="ij")
        ch = [log_k_n[..., None].expand(B, nz, nx, nt), drain.float()[..., None].expand(B, nz, nx, nt),
              xx.expand(B, -1, -1, -1), zz.expand(B, -1, -1, -1), tt.expand(B, -1, -1, -1)]
        if q is not None:
            ch.append((q / self.q_scale)[:, None, None, :].expand(B, nz, nx, nt))
        if extra is not None:
            ch += [extra[:, i, None, None, None].expand(B, nz, nx, nt) for i in range(extra.shape[1])]
        return torch.stack(ch, dim=1)

    def step_response(self, log_k_n, drain):
        """G: (B, nt, nz, nx), monotone decreasing in time, 0 on drains."""
        h = self._raw(log_k_n, drain)                                  # (B, nt, nz, nx)
        G = torch.exp(-torch.cumsum(F.softplus(h + self.bias), dim=1))
        return G * (~drain).unsqueeze(1)

    def forward(self, log_k_n, drain, q, extra=None):
        """u (kPa): (B, nt, nz, nx) for load history q (B, nt) in kPa; extra: (B, n_extra) scalars."""
        if self.mode == "duhamel":
            return superpose(self.step_response(log_k_n, drain), q)
        h = self._raw(log_k_n, drain, q, extra)
        if self.mode == "monotone":
            u = q[:, :, None, None] - torch.cumsum(F.softplus(h + self.bias), dim=1) * self.sigma_step
        else:
            u = h * self.q_scale
        return u * (~drain).unsqueeze(1)


def superpose(G, q):
    """Discrete Duhamel sum. G: (B, nt, nz, nx) unit-step response; q: (B, nt) load at steps 1..nt."""
    dq = q - torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], dim=1)
    u = torch.zeros_like(G)
    nt = G.shape[1]
    for j in range(nt):
        u[:, j:] = u[:, j:] + dq[:, j, None, None, None] * G[:, : nt - j]
    return u


def load_surrogate(path, device="cpu", keep_on_device=False):
    """Return predict(log_k_eff, drain, q) -> u for either the 2-D FNO or the space-time operator."""
    from config import Config
    cfg = Config()
    ck = torch.load(path, map_location="cpu")
    stats = ck["stats"]
    if ck.get("arch", "fno2d") == "fno2d":
        from fno import FNO2d, build_inputs
        m = FNO2d(4 + cfg.nt, cfg.nt, width=ck["width"], modes=tuple(ck.get("modes2d", (12, 16)))); m.load_state_dict(ck["model"]); m.eval().to(device)
        def predict(lk, dr, q):
            out = m(build_inputs(lk.to(device), dr.to(device), q.to(device), stats, cfg.q_scale), dr.to(device)) * cfg.q_scale
            return out if keep_on_device else out.cpu()
    else:
        m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]),
                              backbone=ck.get("backbone", "fno3d"), n_extra=ck.get("n_extra", 0), **ck.get("don", {}))
        m.load_state_dict(ck["model"]); m.eval().to(device)
        def predict(lk, dr, q):
            out = m(((lk - stats["mu"]) / stats["sd"]).to(device), dr.to(device), q.to(device))
            return out if keep_on_device else out.cpu()
    return predict
