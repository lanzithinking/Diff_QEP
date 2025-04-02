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

    def lhs(self, mu, var=None):
        [u_d, u_b, Lap_u], [v_d, v_b, Lap_v] = self.extract_solution(mu, var)
        lhs_u = torch.cat([-Lap_u + self.alpha * u_d.pow(self.m),u_b],-1)
        lhs_v = torch.cat([Lap_v + self.alpha**2 * v_d.sqrt().pow(self.m)**2,v_b],-1)
        return lhs_u, lhs_v

    def extract_solution(self, mu, var=None):
        Nd, dim = self.X_domain.shape
        u_d, u_b = mu[...,:Nd,0], mu[...,Nd:,0]
        Lap_u = mu[...,:Nd,-dim:].sum(-1)
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:Nd,0], var[...,Nd:,0]
        Lap_v = var[...,:Nd,-dim:].sum(-1)
        return [u_d, u_b, Lap_u], [v_d, v_b, Lap_v]