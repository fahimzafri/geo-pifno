"""2-D Fourier neural operator (Li et al., ICLR 2021) adapted to consolidation.

Input channels  : z-scored ln k_eff, drain mask, x/W, z/H, and the load history q(t_1..t_T)/q_scale
                  broadcast over space (the construction schedule is a functional input).
Output channels : u(t_1..t_T)/q_scale. Drain cells are forced to u = 0 (hard boundary constraint).
Coordinates are normalised, so a trained model can be queried on a finer grid (zero-shot super-resolution).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        s = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(s * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, _, H, W = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = min(self.m1, H // 2), min(self.m2, W // 2 + 1)
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m1, :m2], self.w1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m1:, :m2], self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(H, W))


class FNO2d(nn.Module):
    def __init__(self, in_ch, out_ch, width=32, modes=(12, 16), n_layers=4, pad=8):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, *modes) for _ in range(n_layers)])
        self.skip = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_ch, 1))

    def forward(self, x, drain):
        x = self.lift(x)
        x = F.pad(x, [0, self.pad, 0, self.pad])          # non-periodic domain
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + w(x)
            if i < len(self.spec) - 1:
                x = F.gelu(x)
        x = x[..., : x.shape[-2] - self.pad, : x.shape[-1] - self.pad]
        y = self.proj(x)
        return y * (~drain).unsqueeze(1)


def build_inputs(log_k_eff, drain, q, stats, q_scale):
    """Assemble network input tensor (B, C, nz, nx) from physical quantities."""
    B, nz, nx = log_k_eff.shape
    zz, xx = torch.meshgrid(torch.linspace(0, 1, nz, device=log_k_eff.device),
                            torch.linspace(0, 1, nx, device=log_k_eff.device), indexing="ij")
    k_n = (log_k_eff - stats["mu"]) / stats["sd"]
    qc = (q / q_scale)[..., None, None].expand(B, q.shape[1], nz, nx)
    return torch.cat([k_n.unsqueeze(1), drain.unsqueeze(1).float(),
                      xx.expand(B, 1, nz, nx), zz.expand(B, 1, nz, nx), qc], dim=1)
