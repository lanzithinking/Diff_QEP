from Gram_matrix import Gram_matrix_assembly, construct_Theta_test
from sample_points import sampled_pts_grid
import numpy as np
import torch, warnings


class Burgers(object):
    # u_t+ \alpha u u_x-\nu u_{xx}=0, domain (t,x) in [0,1]*[-1,1] 
    def __init__(self, alpha=1.0, nu=0.2, bdy=None, rhs=None, domain=np.array([[0, 1], [-1, 1]])):
        self.alpha = alpha
        self.nu = nu
        self.bdy = bdy
        self.rhs = rhs
        self.domain = domain

    def sampled_pts(self, N_domain, N_boundary, sampled_type='random'):
        Xd, Xb = sampled_pts_grid(N_domain, N_boundary, self.domain, time_dependent=True)
        if sampled_type == 'random':
            Xd += np.random.randn(*Xd.shape) * 1e-2
        elif sampled_type == 'grid':
            warnings.warn('Grid points for Burgers equation may give wrong solution', UserWarning)
        else:
            raise ValueError('sampled_type should be grid or random')
        self.X_domain = torch.from_numpy(Xd)
        self.X_boundary = torch.from_numpy(Xb)
        self.rhs_f = self.rhs(self.X_domain[:,0], self.X_domain[:,1])
        self.bdy_g = self.bdy(self.X_boundary[:,0], self.X_boundary[:,1])

    def Gram_matrix(self, K, nugget):
        self.kernel = K
        Theta = Gram_matrix_assembly(self.X_domain, self.X_boundary, self.__class__.__name__, self.kernel)
        N_domain = self.X_domain.shape[0]
        if nugget['t'] == 'adaptive':
            # calculate trace
            trace1 = torch.trace(Theta[:N_domain, :N_domain])
            trace2 = torch.trace(Theta[N_domain:2*N_domain, N_domain:2*N_domain])
            trace3 = torch.trace(Theta[2*N_domain:3*N_domain, 2*N_domain:3*N_domain])
            trace4 = torch.trace(Theta[3*N_domain:, 3*N_domain:])
            ratio = [trace1/trace4, trace2/trace4, trace3/trace4]
            self.Theta = Theta + nugget['v'] * torch.diag(torch.cat((
                ratio[0] * torch.ones(N_domain),
                ratio[1] * torch.ones(N_domain),
                ratio[2] * torch.ones(N_domain),
                torch.ones(N_domain + self.X_boundary.shape[0]))))
        elif nugget['t'] == 'identity':
            self.Theta = Theta + nugget['v'] * torch.eye(Theta.shape[0])
        elif nugget['t'] == 'none':
            self.Theta = Theta
        else:
            raise ValueError('nugget type should be adaptive, identity or none')

    def Gram_Cholesky(self):
        try:
            self.L = torch.linalg.cholesky(self.Theta)
        except:
            raise ValueError('Cholesky factorization failed: maybe nugget is too small!')

    def loss(self, z):
        # z of size 3*N_domain
        N_domain = self.X_domain.shape[0]
        v0 = z[:N_domain]
        v2 = z[N_domain:2*N_domain]
        v3 = z[2*N_domain:]
        vv = torch.cat((self.nu*v3+self.rhs_f-self.alpha*v0*v2, # PDE: u_t+ \alpha u u_x-\nu u_{xx}=0
                        v2, # u_x
                        v3, # u_{xx}
                        v0, # u
                        self.bdy_g))
        r = torch.linalg.solve(self.L, vv).pow(2).sum()
        q = 2
        return (1-q/2) * vv.shape[0] * torch.log(r) + r.pow(q/2)
    
    def grad_loss(self, z):
        return torch.autograd.grad(self.loss(z), z, create_graph=True, only_inputs=True, )[0]

    def Hessian_GN(self, z):
        N_domain = self.X_domain.shape[0]
        N_boundary = self.X_boundary.shape[0]
        v0 = z[:N_domain]
        v2 = z[N_domain:2*N_domain]
        mtx = torch.zeros((4*N_domain+N_boundary, 3*N_domain), dtype=z.dtype)
        mtx1 = torch.cat((-self.alpha*v2.diag(), -self.alpha*v0.diag(), self.nu*torch.eye(N_domain)), dim=1)
        mtx[0:N_domain, :] = mtx1
        mtx[N_domain:2*N_domain, N_domain:2*N_domain] = torch.eye(N_domain)
        mtx[2*N_domain:3*N_domain, 2*N_domain:3*N_domain] = torch.eye(N_domain)
        mtx[3*N_domain:4*N_domain, :N_domain] = torch.eye(N_domain)
        ss = torch.linalg.solve(self.L, mtx)
        return 2 * ss.T @ ss


    def GN_method(self, max_iter=10, step_size=1, initial_sol='rdm', print_hist=True):
        if initial_sol == 'rdm':
            self.solution = None # torch.randn(0.0, 1.0, (3*self.N_domain))
        self.solution = initial_sol.requires_grad_(True)
        self.loss_hist = [ self.loss(self.solution) ]   # initial loss
        if torch.isnan(self.loss_hist[0]):
            raise ValueError('Loss is nan: maybe nugget is too small!')
        if print_hist:
            print(f'iter = 0\tLoss = {self.loss_hist[-1].item()}')  # print out history
        for iter in range(1, max_iter+1):
            temp = torch.linalg.solve(self.Hessian_GN(self.solution), self.grad_loss(self.solution))
            self.solution = self.solution - step_size * temp    # not in-place due to requires_grad=True
            self.loss_hist.append(self.loss(self.solution))
            if torch.isnan(self.loss_hist[-1]):
                raise ValueError('Loss is nan: maybe nugget is too small!')
            if print_hist:
                print(f'iter = {iter}\tLoss = {self.loss_hist[-1].item()}')
        N_domain = self.X_domain.shape[0]
        v0 = self.solution[:N_domain]
        v2 = self.solution[N_domain:2*N_domain]
        v3 = self.solution[2*N_domain:]
        self.sol_sampled_pts = v0
        self.solution = torch.cat((self.nu*v3+self.rhs_f-self.alpha*v0*v2, v2, v3, v0, self.bdy_g), axis=0).detach()

    def test(self, X_test):
        self.X_test = X_test.to(self.X_domain.dtype)
        Theta = construct_Theta_test(self.X_test, self.X_domain, self.X_boundary, self.__class__.__name__, self.kernel)
        self.extended_sol = Theta @ torch.linalg.solve(self.L.T, torch.linalg.solve(self.L, self.solution))

    def plot_solution(self):
        N_domain = self.X_domain.shape[0]
        x = self.X_domain.T[1]
        t = self.X_domain.T[0]
        u = self.solution[3*N_domain:4*N_domain]
        u_t = self.solution[:N_domain]
        u_x = self.solution[N_domain:2*N_domain]
        u_xx = self.solution[2*N_domain:3*N_domain]
        residual = u_t + self.alpha * u * u_x - self.nu * u_xx - self.rhs_f
        # PDE: u_t+ \alpha u u_x-\nu u_{xx}=0
        import plotly.graph_objects as go
        return go.Figure(data=[
                go.Scatter3d(x=x, y=t, z=u, name='u', mode='markers', marker=dict(size=3)),
                go.Scatter3d(x=x, y=t, z=u_t, name='u_t', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=x, y=t, z=u_x, name='u_x', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=x, y=t, z=u_xx, name='u_xx', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=x, y=t, z=residual, name='residual', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=self.X_test.T[1], y=self.X_test.T[0], z=self.extended_sol,
                            name='test', mode='markers', marker=dict(size=3)),
                go.Scatter3d(x=self.X_boundary.T[1], y=self.X_boundary.T[0],
                            z=self.solution[4*N_domain:],
                            name='boundary', mode='markers', marker=dict(size=3))],
            layout=dict(scene=dict(xaxis=dict(range=[-1,1]), yaxis=dict(title='t', range=[0,1]))))