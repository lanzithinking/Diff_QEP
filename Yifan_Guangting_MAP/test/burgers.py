import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from PDEs import Burgers
from kernels import Gaussian_kernel
import torch, numpy as np


burgers = Burgers(alpha=1.0, nu=0.0, domain = np.array([[0, 2], [-1.5, 1.5]]))
burgers.qEP = 2     # GP
burgers.X_domain = torch.cartesian_prod(
            torch.linspace(0, 1.5, 31),
            torch.linspace(-1.5, 1.5, 61)).to(torch.float64)
burgers.X_boundary = burgers.X_domain[:61]
burgers.X_domain = burgers.X_domain[61:]
# burgers.X_domain += torch.randn_like(burgers.X_domain) * 0.01
burgers.rhs_f = torch.zeros(burgers.X_domain.shape[0], dtype=burgers.X_domain.dtype)
burgers.bdy_g = (burgers.X_boundary[:, 1] < 0).to(burgers.X_domain.dtype)
burgers.Gram_matrix(Gaussian_kernel(sigma=[0.3, 0.05]), {'t': 'adaptive', 'v': 1e-5})
burgers.solution = torch.zeros(3*burgers.X_domain.shape[0])
burgers.BFGS_method(max_iter=1000)
burgers.test(torch.cartesian_prod(torch.linspace(0, 1, 41), torch.linspace(-1, 1, 81)))
burgers.plot_solution().write_html(f'html/BurgersInvicidRiemann-{burgers.qEP}.html')