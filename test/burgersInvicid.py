import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))


from PDEs import Burgers
from kernels import Gaussian_kernel
from Gram_matrix import Gram_matrix_assembly
import torch, numpy as np


class BurgersInvicid(Burgers):
    def __init__(self, domain=dict(nt=20, nx=20, tlim=[0, 1], xlim=[-1, 1])):
        t = torch.linspace(*domain['tlim'], domain['nt'])
        x = torch.linspace(*domain['xlim'], domain['nx'])
        tt, xx = torch.meshgrid(t, x, indexing='ij')
        tx = torch.stack((tt, xx)).permute(1, 2, 0).reshape(-1, 2)
        assert (tx == torch.cartesian_prod(t, x)).all()
        domain['t'] = t.to(torch.float64)
        domain['x'] = x.to(torch.float64)
        domain['tt'] = tt.to(torch.float64)
        domain['xx'] = xx.to(torch.float64)
        domain['tx'] = tx.to(torch.float64)
        self.domain = domain
    
    def sampled_pts(self):
        self.X_domain = self.domain['tx']
        self.X_boundary = torch.cartesian_prod(torch.zeros(1),
            torch.linspace(*self.domain['xlim'], self.domain['nx']*10)).to(torch.float64)
        self.rhs_f = torch.zeros(self.X_domain.shape[0], dtype=self.X_domain.dtype)
        self.bdy_g = (self.X_boundary[:, 1] < 0).to(self.X_domain.dtype)

    def Gram_matrix(self, K, nugget):
        self.kernel = K
        Theta = Gram_matrix_assembly(self.X_domain, self.X_boundary,
                    self.__class__.__base__.__name__, self.kernel)
        Nd = self.X_domain.shape[0]
        # No need to calculate the u_xx portion of the Gram matrix
        index = torch.ones(Theta.shape[0]).to(torch.bool)
        index[2*Nd:3*Nd] = False
        Theta = Theta[index][:, index]
        if nugget['t'] == 'adaptive':
            # calculate trace
            trace1 = torch.trace(Theta[:Nd, :Nd])
            trace2 = torch.trace(Theta[Nd:2*Nd:, Nd:2*Nd])
            trace3 = torch.trace(Theta[2*Nd:, 2*Nd:])
            ratio = [ trace1 / trace3, trace2 / trace3 ]
            self.Theta = Theta + nugget['v'] * torch.diag(torch.cat((
                ratio[0] * torch.ones(Nd), ratio[1] * torch.ones(Nd),
                torch.ones(Nd + self.X_boundary.shape[0]))))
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
        Nd = self.X_domain.shape[0]
        v0 = z[:Nd]   # u
        v2 = z[Nd:]   # u_x
        # u_t is eliminated as u_t = -u*u_x
        vv = torch.cat((self.rhs_f - v0*v2, v2, v0, self.bdy_g))
        r = torch.linalg.solve(self.L, vv).pow(2).sum()
        return (1-self.qEP/2) * vv.shape[0] * torch.log(r) + r.pow(self.qEP/2)
    
    def extract_solution(self):
        self.solution = self.solution.detach()

    def plot_solution(self):
        Nd = self.X_domain.shape[0]
        t = self.X_domain.T[0]
        x = self.X_domain.T[1]
        u = self.solution[:Nd]
        u_x = self.solution[Nd:]
        np.save('data/BurgersInvicid.npy',
                torch.stack((t, x, u, u_x), axis=1).numpy())
        import plotly.graph_objects as go
        return go.Figure(data=[
            go.Scatter3d(x=x, y=t, z=u, name='u', mode='markers', marker=dict(size=3)),
            go.Scatter3d(x=x, y=t, z=u_x, name='u_x', mode='markers', marker=dict(size=2))],
            layout=dict(scene=dict(
                xaxis=dict(range=[self.domain['xlim'][0], self.domain['xlim'][1]]),
                yaxis=dict(title='t', range=[self.domain['tlim'][0], self.domain['tlim'][1]]))))

burgers = BurgersInvicid(dict(nt=25, nx=50, tlim=[0, 1], xlim=[-1, 1]))
burgers.qEP = 2.0
burgers.sampled_pts()
burgers.Gram_matrix(Gaussian_kernel(sigma=0.1), {'t': 'adaptive', 'v': 1e-7})
burgers.solution = torch.zeros(burgers.X_domain.shape[0]*2, dtype=burgers.X_domain.dtype)
# burgers.solution = torch.from_numpy(np.load('data/BurgersInvicid.npy')[:, -2:].flatten())
burgers.BFGS_method(max_iter=2000)
burgers.plot_solution().write_html('html/BurgersInvicid.html')