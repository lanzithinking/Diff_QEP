import numpy as np
import torch
from torch.autograd.functional import jacobian
from linear_operator.operators import DiagLinearOperator

import sys
sys.path.insert(0,'../util')
from sample_points import sampled_pts_grid


class Elliptic_Inverse(object):
    """
    - exp(a(x))(\nabla a * \nabla u + \Delta u(x)) = f(x), x \in \Omega
    u(x) = g(x), x \in \partial\Omega
    o(x) = u(x), x \in \Omega_o
    """
    def __init__(self, gamma=1e-3, bdy=None, rhs=None, domain=np.array([[0, 1], [0, 1]]), sol=None):
        self.gamma = gamma
        self.bdy = bdy
        self.rhs = rhs
        self.sol = sol
        self.domain = domain
        self.dim = self.domain.shape[0]

    def sampled_pts(self, N_domain, N_boundary, N_observation=0, obs_cond=None, sampled_type='grid'):
        Xd, Xb = sampled_pts_grid(N_domain, N_boundary, self.domain, time_dependent=False)
        if sampled_type == 'random':
            Xd += torch.randn(*Xd.shape) * 1e-2
        elif sampled_type == 'grid':
            pass
        else:
            raise ValueError('sampled_type should be grid or random')
        self.X_domain = Xd
        self.X_boundary = Xb
        self.Nd, self.Nb = self.X_domain.shape[0], self.X_boundary.shape[0]
        self.No = N_observation
        self.rhs_f = self.rhs(self.X_domain)
        self.bdy_g = self.bdy(self.X_boundary)
        self.obs_i = torch.ones(self.Nd).multinomial(self.No, generator=torch.Generator().manual_seed(2025)) if self.No>0 else  torch.zeros(self.Nd).bool() # index for observation points
        self.obs_p = self.X_domain[self.obs_i]
        if self.No>0 and callable(obs_cond):
            cond = obs_cond(self.obs_p)
            self.obs_p = self.obs_p[cond]
            self.obs_i = self.obs_i[cond]
            self.No = cond.sum().item()
        if self.sol is None:
            self.obs_v = torch.tensor([])
        else:
            self.obs_p, self.obs_v = self.sol(self.obs_p)
            self.obs_v += self.gamma * torch.randn(*self.obs_v.shape, device=self.obs_v.device)
        
    def loss(self, mu, power=2.0):
        lhs_u = self.lhs_f(mu)
        e_u = lhs_u - torch.cat([self.rhs_f, self.bdy_g, self.obs_v],-1)  # PDE residual
        r = e_u.pow(2).sum(-1)
        res = .5* r.pow(power/2.0)
        if power!=2: res += .5*(1-power/2) * (self.Nd+self.Nb+self.No) * r.log()
        return res.mean(-1), e_u[...,:self.Nd]
    
    def lhs_f(self, u_):
        u_d, u_b, du, Lap_u, a_d, da = self.extract_solution(u_)[0]
        lhs = torch.cat([-torch.exp(a_d)*( (da*du).sum(-1) + Lap_u ),u_b,u_d[self.obs_i]],-1)
        return lhs
    
    def d_lhs(self, u_):
        u_.requires_grad = True
        return jacobian(self.lhs_f, u_)
    
    def linearization(self, u_):
        fun = self.lhs_f(u_)
        jac = self.d_lhs(u_)
        return fun, jac
    
    def propagate_distribution(self, mu, covar, u0=None, linrz = None, interleaved=True, eps=1e-6, diag=True):
        if u0 is None: u0 = mu
        if linrz is None: linrz = self.linearization(u0)
        fun, jac = linrz
        mu_ = fun + (jac*(mu-u0)).sum(dim=tuple(range(-mu.ndim, 0)))
        if not interleaved: jac = jac.transpose(-1,-2)
        jac = jac.reshape(*jac.shape[:-2],-1)
        jac = jac.permute(tuple(range(1,covar.batch_dim+1))+(0,-1))
        if not diag:
            covar_ = jac.matmul(covar).matmul(jac.transpose(-1,-2))
            if covar.batch_dim>0: covar_ = covar_.sum(tuple(range(covar.batch_dim)))
            covar_ += eps*torch.eye(covar_.shape[0], device=covar.device)
        else:
            var_ = (jac.matmul(covar)*jac).sum(-1)
            if covar.batch_dim>0: var_ = var_.sum(tuple(range(covar.batch_dim)))
            covar_ = DiagLinearOperator(var_+eps)
        return mu_, covar_

    def extract_solution(self, mu, var=None):
        u_d, u_b = mu[...,0,:self.Nd,0], mu[...,0,self.Nd:,0]
        du = mu[...,0,:self.Nd,1:1+self.dim]
        Lap_u = mu[...,0,:self.Nd,-self.dim:].sum(-1)
        a_d = mu[...,1,:self.Nd,0]
        da = mu[...,1,:self.Nd,1:1+self.dim]
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,0,:self.Nd,0], var[...,0,self.Nd:,0]
        dv = var[...,0,:self.Nd,1:1+self.dim]
        Lap_v = var[...,0,:self.Nd,-self.dim:].sum(-1)
        w_d = var[...,1,:self.Nd,0]
        dw = var[...,1,:self.Nd,1:1+self.dim]
        return [u_d, u_b, du, Lap_u, a_d, da], [v_d, v_b, dv, Lap_v, w_d, dw]

    def plot_solution(self, u, ax=None, **kwargs):
        import matplotlib.pyplot as plt
        x, y = self.X_domain[:,0], self.X_domain[:,1]
        N_pts = int(np.sqrt(self.Nd+self.Nb))-2
        x = x.reshape((N_pts,)*2)
        y = y.reshape((N_pts,)*2)
        if ax is None:
            ax = plt.gca()
        ctf = ax.contourf(x, y , u, **kwargs)
        clb = plt.colorbar(ctf, ax=ax)
        clb.ax.tick_params(labelsize = ax.yaxis.get_tick_params()['labelsize'])