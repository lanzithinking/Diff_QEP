import sys, torch
sys.path.insert(0, 'src')

from PDEbase import PDE

class Burger(PDE):
    """
    u_t + alpha u u_x - nu u_xx = 0, (x, t) in (-1,1)x[0,1]
    u(x, 0) = -sin(pi * x), x in (-1,1)
    u(-1,t) = u(1,t) = 0, t in [0,1]
    """

    def __init__(self, alpha=1.0, nu=0.02, bdy_g=None, rhs_f=None, domain=None):
        self.vars = [ 'x', 't' ]
        self.alpha = alpha
        self.nu = nu
        self.bdy_g = bdy_g
        self.rhs_f = rhs_f
        self.domain = domain
        self.time_dependent = True
        self.num_u_diff = 4 # u, u_x, u_t, u_xx

    def lhs(self, u):
        u_d, u_b, du, u_xx = self.extract_solution(u)[0]
        return torch.cat([
            du[:,1] + self.alpha * u_d * du[:,0] - self.nu * u_xx,
            u_b], -1)

    def extract_solution(self, mu, var=None):
        Nd = self.X_domain.shape[0]
        u_d, u_b = mu[...,:Nd,0], mu[...,Nd:,0]
        du = mu[...,:Nd,1:3]
        u_xx = mu[...,:Nd,3]
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:Nd,0], var[...,Nd:,0]
        dv = var[...,:Nd,1:3]
        v_xx = var[...,:Nd,3]
        return [u_d, u_b, du, u_xx], [v_d, v_b, dv, v_xx]