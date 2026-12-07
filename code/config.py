"""Problem configuration for PI-FNO consolidation of soft clay with PVDs under staged loading.

Units: metres, days, kPa.  Plane-strain cross-section (x = horizontal, z = depth, z=0 at ground surface).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Config:
    # ---- geometry / grid -------------------------------------------------
    width: float = 20.0          # m, horizontal extent of the analysed strip
    depth: float = 10.0          # m, soft clay thickness
    nx: int = 64                 # cells in x
    nz: int = 32                 # cells in z
    # ---- time -------------------------------------------------------------
    t_end: float = 365.0         # days
    nt: int = 48                 # implicit time steps == output snapshots
    # ---- soil -------------------------------------------------------------
    gamma_w: float = 9.81        # kN/m3
    mv: float = 1.0e-3           # 1/kPa, coefficient of volume compressibility (uniform here)
    log_k_mean: float = np.log(1.0e-9 * 86400.0)  # ln k, k in m/day (1e-9 m/s)
    log_k_std: float = 0.8       # std of ln k (COV of k ~ 0.95)
    theta_h: float = 8.0         # m, horizontal scale of fluctuation
    theta_v: float = 1.5         # m, vertical scale of fluctuation
    kh_over_kv: float = 2.0      # anisotropy ratio
    n_kl: int = 64               # retained Karhunen-Loeve modes
    # ---- drains (prefabricated vertical drains, plane-strain equivalent) --
    drain_spacing_range: tuple = (1.5, 3.0)      # m
    drain_depth_frac_range: tuple = (0.6, 1.0)   # penetration / clay depth
    smear_ratio_range: tuple = (0.2, 0.6)        # k_smear / k_undisturbed
    # ---- loading (staged embankment) --------------------------------------
    n_stages_range: tuple = (1, 3)
    q_total_range: tuple = (40.0, 100.0)         # kPa final embankment load
    q_scale: float = 100.0                       # kPa used to normalise u
    # ---- boundary ---------------------------------------------------------
    bottom_drained: bool = False
    # ---- load distribution with depth ------------------------------------
    # None = wide fill (load uniform with depth). Otherwise nz values (top to bottom) multiplying q(t): the applied
    # total-stress increment is q(t) * q_shape(z), e.g. the elastic stress under an embankment centreline.
    # The load stays separable in z and t, so Duhamel superposition in q(t) remains exact.
    q_shape: tuple = None

    def load_shape(self):
        """(nz, 1) array: depth profile of the load (ones for a wide fill)."""
        if self.q_shape is None:
            return np.ones((self.nz, 1))
        s = np.asarray(self.q_shape, float).reshape(self.nz, 1)
        return s

    @property
    def dx(self):
        return self.width / self.nx

    @property
    def dz(self):
        return self.depth / self.nz

    @property
    def times(self):
        return np.linspace(0.0, self.t_end, self.nt + 1)[1:]   # output times (exclude t=0)

    @property
    def dt(self):
        return self.t_end / self.nt

    def grid(self):
        x = (np.arange(self.nx) + 0.5) * self.dx
        z = (np.arange(self.nz) + 0.5) * self.dz
        return np.meshgrid(x, z)   # shapes (nz, nx)
