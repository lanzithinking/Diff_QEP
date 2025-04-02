import sys, torch
sys.path.insert(0, 'src')

from PDEbase import PDE

class Burger(PDE):
    """
    \partial_t u+ \alpha u \partial_x u - \nu \partial_x^2 u = 0, (x, t) \in (-1,1)x[0,1], alpha=1, nu = 0.02
    u(x, 0) = -\sin \pi x, x \in (-1,1)
    u(-1,t) = u(1,t) = 0, t \in [0,1]
    """
    def __init__(self, alpha=1.0, nu=0.02, bdy_g=None, rhs_f=None, domain=None):
        self.alpha = alpha
        self.nu = nu
        self.bdy_g = bdy_g
        self.rhs_f = rhs_f
        self.domain = domain
        self.time_dependent = True

    def lhs(self, mu, var=None):
        dim = self.X_domain.shape[1]
        [u_d, u_b, du, d2u_x], [v_d, v_b, dv, d2v_x] = self.extract_solution(mu, var)
        lhs_u = torch.cat([du[:,-1] + self.alpha*u_d*du[:,:-1].squeeze() - self.nu*d2u_x[:,:dim-1].squeeze(),u_b],-1)
        lhs_v = torch.cat([dv[:,-1] + self.alpha**2*v_d*dv[:,:-1].squeeze() + self.nu**2*d2v_x[:,:dim-1].squeeze(),v_b],-1)
        return lhs_u, lhs_v
    
    def extract_solution(self, mu, var=None):
        Nd, dim = self.X_domain.shape
        u_d, u_b = mu[...,:Nd,0], mu[...,Nd:,0]
        du = mu[...,:Nd,1:1+dim]
        d2u_x = mu[...,:Nd,1+dim:]
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:Nd,0], var[...,Nd:,0]
        dv = var[...,:Nd,1:1+dim]
        d2v_x = var[...,:Nd,1+dim:]
        return [u_d, u_b, du, d2u_x], [v_d, v_b, dv, d2v_x]