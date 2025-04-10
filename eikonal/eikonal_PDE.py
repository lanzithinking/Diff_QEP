import torch
from PDEbase import PDE

class Eikonal(PDE):
    """
    |∇u(x)|² - ε·Δu(x) = f(x)², x ∈ Ω
    u(x) = 0, x ∈ ∂Ω
    """
    def __init__(self, eps=0.1, bdy_g=None, rhs_f=None, domain=None):
        self.vars = [ 'x', 'y' ]
        self.eps = eps
        self.rhs_f = rhs_f
        self.bdy_g = bdy_g
        self.domain = domain

    def lhs(self, mu, var=None):
        [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v] = self.extract_solution(mu, var)
        lhs_u = torch.cat([du.square().sum(-1) - self.eps*Lap_u,u_b],-1)
        lhs_v = torch.cat([dv.abs().sum(-1)**2 + self.eps**2*Lap_v,v_b],-1)
        return lhs_u, lhs_v

    def extract_solution(self, mu, var=None):
        Nd, dim = self.X_domain.shape
        u_d, u_b = mu[...,:Nd,0], mu[...,Nd:,0]
        du = mu[...,:Nd,1:1+dim]
        Lap_u = mu[...,:Nd,1+dim:].sum(-1)
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:Nd,0], var[...,Nd:,0]
        dv = var[...,:Nd,1:1+dim]
        Lap_v = var[...,:Nd,1+dim:].sum(-1)
        return [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v]
