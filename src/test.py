import unittest
import numpy as np
import torch
from kernels import Gaussian_kernel

class TestKernelMethods(unittest.TestCase):
    def test_D_kappa(self):
        kernel = Gaussian_kernel(sigma=[0.3, 0.05])
        data = np.load('data/kernel_x1_y1.npy') # Yifan Chen's result
        vars = dict(
            x1 = torch.from_numpy(data[0]).requires_grad_(True),
            y1 = torch.from_numpy(data[1]).requires_grad_(True),
            x2 = torch.from_numpy(data[2]).requires_grad_(True),
            y2 = torch.from_numpy(data[3]).requires_grad_(True))
        diff = kernel.D_kappa(['x1', 'y1'], vars).detach().numpy() - data[4]
        self.assertLess(np.abs(diff).sum(), 1e-12)
        self.assertLess(np.square(diff).sum(), 1e-26)

    def test_Gram_matrix_assembly(self):
        from PDEs import Eikonal
        eikonal = Eikonal(0.1,
            bdy = lambda x1, x2: torch.zeros_like(x1+x2),
            rhs = lambda x1, x2: torch.ones_like(x1+x2),
            domain=np.array([[0, 1], [0, 1]]))
        eikonal.sampled_pts(1000, 200, sampled_type='grid')
        eikonal.Gram_matrix(Gaussian_kernel(sigma=0.2), {'t': 'adaptive', 'v': 1e-5})
        theta = np.load('data/Theta-Eikonal.npy')   # Yifan Chen's result
        diff = eikonal.Theta.numpy() - theta
        self.assertLess(np.abs(diff).sum(), 1e-5)
        self.assertLess(np.square(diff).sum(), 1e-15)

    def test_Burgers(self):
        from PDEs import Burgers
        burgers = Burgers(alpha = 1.0, nu = 0.02,
            bdy = lambda x1, x2: -torch.sin(torch.pi*x2) * (x1==0),
            rhs = lambda x1, x2: 0 * (x1 + x2),
            domain = np.array([[0, 1], [-1, 1]]))
        burgers.qEP = 2     # GP
        burgers.sampled_pts(1000, 200, sampled_type = 'random')
        burgers.Gram_matrix(Gaussian_kernel(sigma=[0.3, 0.05]), {'t': 'adaptive', 'v': 1e-5})
        burgers.solution = torch.randn(3*burgers.X_domain.shape[0])
        burgers.GN_method(max_iter=8)
        burgers.test(torch.cartesian_prod(torch.linspace(0, 1, 41), torch.linspace(-1, 1, 81)))
        burgers.plot_solution().write_html('Burgers.html')

    def test_Eikonal(self):
        from PDEs import Eikonal
        eikonal = Eikonal(0.1,
            bdy = lambda x1, x2: torch.zeros_like(x1+x2),
            rhs = lambda x1, x2: torch.ones_like(x1+x2),
            domain=np.array([[0, 1], [0, 1]]))
        eikonal.qEP = 2     # GP
        eikonal.sampled_pts(1000, 200, sampled_type='grid')
        eikonal.Gram_matrix(Gaussian_kernel(sigma=0.2), {'t': 'adaptive', 'v': 1e-5})
        eikonal.solution = torch.zeros(3*eikonal.X_domain.shape[0])
        eikonal.GN_method(max_iter=8)
        eikonal.plot_solution().write_html('Eikonal.html')
        diff = eikonal.solution.numpy() - np.load('data/solution-Eikonal.npy')
        self.assertLess(np.abs(diff).sum(), 1e-6)
        self.assertLess(np.square(diff).sum(), 1e-15)

    def test_NLElliptic(self):
        from PDEs import Nonlinear_Elliptic
        from torch import sin, pi
        elliptic = Nonlinear_Elliptic(1.0, 3,
            bdy = lambda x1, x2: sin(pi*x1) * sin(pi*x2) +\
                            2 * sin(4*pi*x1) * sin(4*pi*x2),
            rhs = lambda x1, x2: (sin(pi*x1) * sin(pi*x2) +\
                                    2 * sin(4*pi*x1) * sin(4*pi*x2))**3 +\
                                2 * pi**2 * (sin(pi*x1) * sin(pi*x2) +\
                                    32 * sin(4*pi*x1) * sin(4*pi*x2)),
            domain=np.array([[0, 1], [0, 1]]))
        elliptic.qEP = 2     # GP
        elliptic.sampled_pts(900, 124, sampled_type='grid')
        elliptic.Gram_matrix(Gaussian_kernel(sigma=0.2), {'t': 'adaptive', 'v': 1e-13})
        elliptic.solution = torch.zeros(elliptic.X_domain.shape[0])
        elliptic.GN_method(max_iter=4)
        # elliptic.solution = torch.zeros(2 * elliptic.X_domain.shape[0])
        # elliptic.loss = lambda z: elliptic.loss_relaxed(z, 1e-11)
        # elliptic.extract_solution = lambda: setattr(elliptic, 'solution', elliptic.solution.detach())
        # elliptic.BFGS_method(max_iter=1000)
        elliptic.plot_solution().write_html('NLElliptic.html')
        theta = np.load('data/Theta-NLE.npy')   # Yifan Chen's result
        diff = elliptic.Theta.numpy() - theta
        self.assertLess(np.abs(diff).sum(), 1e-6)
        self.assertLess(np.square(diff).sum(), 1e-15)

if __name__ == '__main__':
    unittest.main()