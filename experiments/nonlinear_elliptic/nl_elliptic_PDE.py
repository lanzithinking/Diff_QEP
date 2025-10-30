import sys, torch
sys.path.insert(0,'src')

from PDEbase import PDE

class Nonlinear_Elliptic(PDE):
    """
    - Δu(x) + τ(u(x)) = f(x), x ∈ Ω
    τ(u) = \alpha u^m
    u(x) = g(x), x ∈ ∂Ω
    """
    def __init__(self, alpha=1.0, m=3, bdy_g=None, rhs_f=None, domain=None):
        self.alpha = alpha
        self.m = m
        self.bdy_g = bdy_g
        self.rhs_f = rhs_f
        self.domain = domain
        self.time_dependent = False
        self.num_u_diff = 3 # u, u_xx, u_yy

    def lhs(self, u):
        [u_d, u_b, Lap_u] = self.extract_solution(u)[0]
        return torch.cat([u_d.pow(self.m) - Lap_u, u_b], dim=-1)

    def extract_solution(self, mu, var=None):
        Nd, dim = self.X_domain.shape
        u_d, u_b = mu[...,:Nd,0], mu[...,Nd:,0]
        Lap_u = mu[...,:Nd,-dim:].sum(-1)
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:Nd,0], var[...,Nd:,0]
        Lap_v = var[...,:Nd,-dim:].sum(-1)
        return [u_d, u_b, Lap_u], [v_d, v_b, Lap_v]