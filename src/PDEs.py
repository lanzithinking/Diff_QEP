from Gram_matrix import Gram_matrix_assembly, construct_Theta_test
from sample_points import sampled_pts_grid
import numpy as np
import torch, warnings
from sys import stderr


class PDEs(object):
    X_domain = None
    X_boundary = None
    rhs_f = None
    bdy_g = None
    rhs = None
    bdy = None
    kernel = None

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

        try:
            self.L = torch.linalg.cholesky(self.Theta)
        except:
            raise ValueError('Cholesky factorization failed: maybe nugget is too small!')

    def loss(self, z):
        raise NotImplementedError('loss function should be defined in subclass')

    def grad_loss(self, z):
        return torch.autograd.grad(self.loss(z), z, create_graph=True, only_inputs=True, )[0]

    def Hessian_GN(self, z):
        raise NotImplementedError('Hessian_GN function should be defined in subclass')

    def _log_message(self):
        if torch.isnan(self.loss_hist[-1]):
            raise ValueError('Loss is nan: maybe nugget is too small!')
        return f'iter = {len(self.loss_hist)-1}\tLoss = {self.loss_hist[-1].item()}\n'

    def GN_method(self, max_iter=10, step_size=1, print_hist=True):
        self.solution = self.solution.to(self.Theta.dtype)
        self.loss_hist = [ self.loss(self.solution) ]   # initial loss
        stderr.write(self._log_message()) if print_hist else None
        for _ in range(max_iter):
            self.solution.requires_grad_(True)
            temp = torch.linalg.solve(self.Hessian_GN(self.solution), self.grad_loss(self.solution))
            self.solution = (self.solution - step_size * temp).detach()  # not in-place due to requires_grad=True
            self.loss_hist.append(self.loss(self.solution))
            stderr.write(self._log_message()) if print_hist else None
        self.extract_solution()

    def BFGS_method(self, max_iter=10, step_size=1, print_hist=True):
        self.solution = self.solution.to(self.Theta.dtype).requires_grad_(True)
        self.loss_hist = [ self.loss(self.solution) ]   # initial loss
        stderr.write(self._log_message()) if print_hist else None
        self.optimizer = torch.optim.LBFGS([self.solution], lr=step_size,
            history_size=20, max_iter=max_iter, line_search_fn='strong_wolfe')
        self.optimizer.step(lambda: self.closure(print_hist))
        self.extract_solution()

    def closure(self, print_hist):
        self.optimizer.zero_grad()
        self.loss_hist[-1].detach()
        self.loss_hist.append(self.loss(self.solution))
        self.loss_hist[-1].backward()
        stderr.write(self._log_message()) if print_hist else None
        return self.loss_hist[-1]

    def extract_solution(self):
        raise NotImplementedError('extract_solution function should be defined in subclass')

class Nonlinear_Elliptic(PDEs):
    def __init__(self, alpha=1.0, m=3, bdy=None, rhs=None, domain=np.array([[0, 1], [0, 1]])):
        self.alpha = alpha
        self.m = m
        self.bdy = bdy
        self.rhs = rhs
        self.domain = domain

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
        self.rhs_f = self.rhs(self.X_domain[:,0], self.X_domain[:,1])
        self.bdy_g = self.bdy(self.X_boundary[:,0], self.X_boundary[:,1])

    def Gram_matrix(self, K, nugget):
        self.kernel = K
        Theta = Gram_matrix_assembly(self.X_domain, self.X_boundary, self.__class__.__name__, self.kernel)
        N_domain = self.X_domain.shape[0]
        if nugget['t'] == 'adaptive':
            # calculate trace
            trace1 = torch.trace(Theta[:N_domain, :N_domain])
            trace2 = torch.trace(Theta[N_domain:, N_domain:])
            ratio = trace1 / trace2
            self.Theta = Theta + nugget['v'] * torch.diag(torch.cat((
                ratio * torch.ones(N_domain),
                torch.ones(N_domain + self.X_boundary.shape[0]))))
        elif nugget['t'] == 'identity':
            self.Theta = Theta + nugget['v'] * torch.eye(Theta.shape[0])
        elif nugget['t'] == 'none':
            self.Theta = Theta
        else:
            raise ValueError('nugget type should be adaptive, identity or none')

        try:
            self.L = torch.linalg.cholesky(self.Theta)
        except:
            raise ValueError('Cholesky factorization failed: maybe nugget is too small!')

    def loss(self, z):
        zz = torch.cat((self.alpha * z.pow(self.m) - self.rhs_f, z, self.bdy_g))
        r = torch.linalg.solve(self.L, zz).pow(2).sum()
        return (1-self.qEP/2) * zz.shape[0] * torch.log(r) + r.pow(self.qEP/2)
    
    def loss_relaxed(self, z, pen_lambda):
        Nd = self.X_domain.shape[0]
        v, w = z[:Nd], z[Nd:]
        zz = torch.cat([z, self.bdy_g])
        ss1 = torch.linalg.solve(self.L, zz)
        ss2 = -v + self.alpha * w.pow(self.m) - self.rhs_f  # PDE residual
        r1, r2 = ss1.pow(2).sum(), ss2.pow(2).sum()
        r1 = (1-self.qEP/2) * zz.shape[0] * torch.log(r1) + r1.pow(self.qEP/2)
        # r2 = (1-self.qEP/2) * zz.shape[0] * torch.log(r2) + r2.pow(self.qEP/2)
        stderr.write(f'r1 = {r1.item()}\tr2 = {r2.item()}\n')
        return r1 + r2 / pen_lambda

    def GN_loss(self, z, z_old):
        zz = torch.cat((self.alpha * self.m * z_old.pow(self.m-1) * (z - z_old), z, self.bdy_g))
        return torch.linalg.solve(self.L, zz).pow(2).sum()

    def Hessian_GN(self, z):
        return torch.autograd.functional.hessian(lambda z: self.GN_loss(z, z.detach()), z)

    def extract_solution(self):
        self.solution = torch.cat((self.alpha*self.solution.pow(self.m) - self.rhs_f, self.solution, self.bdy_g),
                                    axis=0).detach()

    def plot_solution(self):
        Nd = self.X_domain.shape[0]
        x = self.X_domain.T[0]
        y = self.X_domain.T[1]
        u = self.solution[Nd:2*Nd]
        np.save(f'data/NLE-q={self.qEP}.npy', u.numpy())
        exact = self.bdy(self.X_domain[:,0], self.X_domain[:,1])
        stderr.write(f'Error = {torch.linalg.norm(u-exact).item()}\n')
        import plotly.graph_objects as go
        return go.Figure(data=[
                go.Scatter3d(x=x, y=y, z=u, name='u', mode='markers', marker=dict(size=3)),
                go.Scatter3d(x=x, y=y, z=exact, name='exact', mode='markers', marker=dict(size=3)),
                go.Scatter3d(x=self.X_boundary.T[0], y=self.X_boundary.T[1], z=self.solution[2*Nd:],
                            name='boundary', mode='markers', marker=dict(size=3))],
            layout=dict(scene=dict(xaxis=dict(range=[0,1]), yaxis=dict(range=[0,1]))))

class Burgers(PDEs):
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


    def loss(self, z):
        # z of size 3*N_domain
        N_domain = self.X_domain.shape[0]
        v0 = z[:N_domain]
        v2 = z[N_domain:2*N_domain]
        v3 = z[2*N_domain:]
        vv = torch.cat((self.nu*v3+self.rhs_f-self.alpha*v0*v2, # u_t eliminated by PDE
                        v2, # u_x
                        v3, # u_{xx}
                        v0, # u
                        self.bdy_g))
        r = torch.linalg.solve(self.L, vv).pow(2).sum()
        return (1-self.qEP/2) * vv.shape[0] * torch.log(r) + r.pow(self.qEP/2)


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

    def extract_solution(self):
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
        np.save('data/Burgers.npy', torch.stack((t, x, u, u_t, u_x, u_xx), axis=1).numpy())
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


class Eikonal(PDEs):
    def __init__(self, eps:float, bdy=None, rhs=None, domain=np.array([[0, 1], [0, 1]])):
        self.eps = eps
        self.bdy = bdy
        self.rhs = rhs
        self.domain = domain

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
        self.rhs_f = self.rhs(self.X_domain[:,0], self.X_domain[:,1])
        self.bdy_g = self.bdy(self.X_boundary[:,0], self.X_boundary[:,1])

    def loss(self, z):
        Nd = self.X_domain.shape[0]
        v0 = z[:Nd]
        v1 = z[Nd:2*Nd]
        v2 = z[2*Nd:]
        v3 = (v1**2 + v2**2 - self.rhs_f**2) / self.eps

        vv = torch.cat((v1, v2, v3, v0, self.bdy_g))
        zz = torch.linalg.solve(self.L, vv)
        r = zz.pow(2).sum()
        return (1-self.qEP/2) * zz.shape[0] * torch.log(r) + r.pow(self.qEP/2)

    def GN_loss(self, z, z_old):
        Nd = self.X_domain.shape[0]
        w1 = z_old[Nd:2*Nd]
        w2 = z_old[2*Nd:]

        v0 = z[:Nd]
        v1 = z[Nd:2*Nd]
        v2 = z[2*Nd:]
        v3 = (2*v1*w1 + 2*v2*w2 - self.rhs_f**2) / self.eps

        vv = torch.cat((v1, v2, v3, v0, self.bdy_g))
        zz = torch.linalg.solve(self.L, vv)
        return zz.pow(2).sum()

    def Hessian_GN(self, z):
        return torch.autograd.functional.hessian(lambda z: self.GN_loss(z, z.detach()), z)

    def extract_solution(self):
        Nd = self.X_domain.shape[0]
        v0 = self.solution[:Nd]
        v1 = self.solution[Nd:2*Nd]
        v2 = self.solution[2*Nd:]
        v3 = (v1**2 + v2**2 - self.rhs_f**2) / self.eps
        self.sol_sampled_pts = v0
        self.solution = torch.cat((v1, v2, v3, v0, self.bdy_g), axis=0).detach()

    def plot_solution(self):
        Nd = self.X_domain.shape[0]
        x = self.X_domain.T[0]
        y = self.X_domain.T[1]
        u_x = self.solution[:Nd]
        u_y = self.solution[Nd:2*Nd]
        u = self.solution[3*Nd:4*Nd]
        residual = self.solution[2*Nd:3*Nd]
        # PDE: -|\nabla u|^2 = f + eps* \Delta u
        import plotly.graph_objects as go
        return go.Figure(data=[
                go.Scatter3d(x=x, y=y, z=u, name='u', mode='markers', marker=dict(size=3)),
                go.Scatter3d(x=x, y=y, z=u_x, name='u_x', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=x, y=y, z=u_y, name='u_y', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=x, y=y, z=residual, name='residual', mode='markers', marker=dict(size=2)),
                go.Scatter3d(x=self.X_boundary.T[0], y=self.X_boundary.T[1], z=self.solution[4*Nd:],
                            name='boundary', mode='markers', marker=dict(size=3))],
            layout=dict(scene=dict(xaxis=dict(range=[0,1]), yaxis=dict(range=[0,1]))))