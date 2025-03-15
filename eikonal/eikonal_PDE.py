import numpy as np
import torch, warnings

import sys
sys.path.insert(0,'../util')
from sample_points import sampled_pts_grid


class Eikonal(object):
    """
    |\nabla u(x)|^2 = f(x)^2 + \epsilon \Delta u(x), x \in \Omega, epsilon = 0.1
    u(x) = 0, x \in \partial\Omega
    """
    def __init__(self, eps=0.1, bdy=None, rhs=None, domain=np.array([[0, 1], [0, 1]])):
        self.eps = eps
        self.bdy = bdy
        self.rhs = rhs
        self.domain = domain
        self.dim = self.domain.shape[0]

    def sampled_pts(self, N_domain, N_boundary, sampled_type='grid'):
        Xd, Xb = sampled_pts_grid(N_domain, N_boundary, self.domain, time_dependent=False)
        if sampled_type == 'random':
            Xd += np.random.randn(*Xd.shape) * 1e-2
        elif sampled_type == 'grid':
            pass
        else:
            raise ValueError('sampled_type should be grid or random')
        self.X_domain = torch.from_numpy(Xd)
        self.X_boundary = torch.from_numpy(Xb)
        self.Nd, self.Nb = self.X_domain.shape[0], self.X_boundary.shape[0]
        self.rhs_f = self.rhs(self.X_domain)
        self.bdy_g = self.bdy(self.X_boundary)
        
    # def _init_sol(self, sol_init=None):
    #     # initialize solution
    #     self.solution = torch.nn.Parameter(torch.zeros(self.X_domain.shape[0]) if sol_init is None else sol_init)
    
    # def loss(self, mu, var=None, power=2.0):
    #     [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v] = self.extract_solution(mu, var)
    #     z_d, z_b, dz, Lap_z = u_d/v_d.sqrt(), u_b/v_b.sqrt(), du/dv.sqrt(), Lap_u/Lap_v.sqrt()
    #     e_d = dz.square().sum(-1) - self.rhs_f.square() - self.eps*Lap_z  # PDE residual
    #     e_b = z_b - self.bdy_g
    #     r = e_d.pow(2).sum(-1) + e_b.pow(2).sum(-1)
    #     res = .5* r.pow(power/2.0)
    #     if power!=2: res += .5*(1-power/2) * (self.Nd+self.Nb) * r.log()
    #     return res.mean(-1), e_d
    
    # def loss(self, mu, var=None, power=2.0):
    #     [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v] = self.extract_solution(mu, var)
    #     e_d = du.square().sum(-1) - self.rhs_f.square() - self.eps*Lap_u  # PDE residual
    #     e_dv = dv.sqrt().square().sum(-1)**2 + self.eps**2*Lap_v
    #     e_b = u_b - self.bdy_g
    #     e_bv = v_b
    #     r = (e_d.pow(2)/e_dv).sum(-1) + (e_b.pow(2)/e_bv).sum(-1)
    #     res = .5* r.pow(power/2.0)
    #     if power!=2: res += .5*(1-power/2) * (self.Nd+self.Nb) * r.log()
    #     return res.mean(-1), e_d
    
    def loss(self, mu, var=None, power=2.0):
        lhs_u, lhs_v = self.lhs(mu, var)
        e_u = lhs_u - torch.cat([self.rhs_f, self.bdy_g],-1)  # PDE residual
        r = (e_u.pow(2)/lhs_v).sum(-1)
        res = .5* r.pow(power/2.0)
        if power!=2: res += .5*(1-power/2) * (self.Nd+self.Nb) * r.log()
        return res.mean(-1), e_u[...,:self.Nd]
    
    # def lhs(self, mu):
    #     u_d, u_b, du, Lap_u = self.extract_solution(mu)[0]
    #     res = torch.cat([du.square().sum(-1) - self.eps*Lap_u, u_b],-1)
    #     return res 
    
    def lhs(self, mu, var=None):
        [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v] = self.extract_solution(mu, var)
        lhs_u = torch.cat([du.square().sum(-1) - self.eps*Lap_u,u_b],-1)
        lhs_v = torch.cat([dv.sqrt().square().sum(-1)**2 + self.eps**2*Lap_v,v_b],-1)
        return lhs_u, lhs_v

    # def extract_solution(self):
    #     self.solution = torch.cat((self.alpha*self.solution.pow(self.m) - self.rhs_f, self.solution, self.bdy_g),
    #                                 axis=0).detach()
    
    def extract_solution(self, mu, var=None):
        u_d, u_b = mu[...,:self.Nd,0], mu[...,self.Nd:,0]
        du = mu[...,:self.Nd,1:1+self.dim]
        Lap_u = mu[...,:self.Nd,1+self.dim:].sum(-1)
        if var is None: var = torch.ones_like(mu)
        v_d, v_b = var[...,:self.Nd,0], var[...,self.Nd:,0]
        dv = var[...,:self.Nd,1:1+self.dim]
        Lap_v = var[...,:self.Nd,1+self.dim:].sum(-1)
        return [u_d, u_b, du, Lap_u], [v_d, v_b, dv, Lap_v]

    # def plot_solution(self):
    #     x = self.X_domain.T[0]
    #     y = self.X_domain.T[1]
    #     u = self.solution[:self.Nd]
    #     exact = self.bdy(self.X_domain)
    #     import plotly.graph_objects as go
    #     return go.Figure(data=[
    #             go.Scatter3d(x=x, y=y, z=u, name='u', mode='markers', marker=dict(size=3)),
    #             go.Scatter3d(x=x, y=y, z=exact, name='exact', mode='markers', marker=dict(size=3)),
    #             go.Scatter3d(x=self.X_boundary.T[0], y=self.X_boundary.T[1], z=self.solution[self.Nd:self.Nd+self.Nb],
    #                         name='boundary', mode='markers', marker=dict(size=3))],
    #         layout=dict(scene=dict(xaxis=dict(range=[0,1]), yaxis=dict(range=[0,1]))))

    def plot_solution(self, u, ax=None, **kwargs):
        import matplotlib.pyplot as plt
        x, y = self.X_domain[:,0], self.X_domain[:,1]
        x = x.reshape((int(np.sqrt(self.Nd)),)*2)
        y = y.reshape((int(np.sqrt(self.Nd)),)*2)
        if ax is None:
            ax = plt.gca()
        ctf = ax.contourf(x, y , u, **kwargs)
        plt.colorbar(ctf, ax=ax)