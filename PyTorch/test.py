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
        from sample_points import sampled_pts_grid
        from Gram_matrix import Gram_matrix_assembly
        domain, boundary = sampled_pts_grid(1000, 200, np.array([[0, 1], [-1, 1]]), time_dependent=True)
        Theta = Gram_matrix_assembly(torch.from_numpy(domain), torch.from_numpy(boundary),
                                    'Burgers', Gaussian_kernel(sigma=[0.3, 0.05]))
        theta = np.load('data/Theta-Burgers.npy')   # Yifan Chen's result
        diff = Theta.numpy() - theta
        self.assertLess(np.abs(diff).sum(), 1e-5)
        self.assertLess(np.square(diff).sum(), 1e-15)

    def test_Burgers(self):
        from PDEs import Burgers
        burgers = Burgers(alpha = 1.0, nu = 0.02,
            bdy = lambda x1, x2: -torch.sin(torch.pi*x2) * (x1==0),
            rhs = lambda x1, x2: 0 * (x1 + x2),
            domain = np.array([[0, 1], [-1, 1]]))
        burgers.sampled_pts(1000, 200, sampled_type = 'random')
        burgers.Gram_matrix(Gaussian_kernel(sigma=[0.3, 0.05]), {'t': 'adaptive', 'v': 1e-5})
        burgers.Gram_Cholesky()
        burgers.GN_method(max_iter=8, initial_sol=torch.from_numpy(np.load('data/init_sol.npy')))
        solution = np.load('data/solution-Burgers.npy') # Yifan Chen's result
        diff = burgers.solution.numpy() - solution
        # self.assertLess(np.abs(diff).mean(), 1e-3)
        # self.assertLess(np.square(diff).mean(), 1e-5)
        burgers.test(torch.cartesian_prod(torch.linspace(0, 1, 41), torch.linspace(-1, 1, 81)))
        burgers.plot_solution().write_html('Burgers.html')

if __name__ == '__main__':
    unittest.main()