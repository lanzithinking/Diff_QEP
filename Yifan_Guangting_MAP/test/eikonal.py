import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../lib')))

from PDEs import Eikonal
from kernels import Gaussian_kernel
import argparse, torch
import numpy as np

# Set up argument parser
parser = argparse.ArgumentParser(description='qEP solver for Eikonal PDE.')
parser.add_argument('--eps', type=float, default=0.1, help='PDE parameter (default: 0.1)')
parser.add_argument('--qEP', type=float, default=2.0, help='q of qEP (default: 2.0)')
parser.add_argument('--opt', type=str, default='LBFGS', help='Optimizer (default: LBFGS)')
parser.add_argument('--max_iter', type=int, default=1000, help='Max number of iterations (default: 1000)')

# Parse arguments
args = parser.parse_args()
sys.stderr.write(f'eps={args.eps}, qEP={args.qEP}\n')
name = f'Eikonal_eps={args.eps}_qEP={args.qEP}'
eikonal = Eikonal(args.eps,
    bdy = lambda x1, x2: torch.zeros_like(x1+x2),
    rhs = lambda x1, x2: torch.ones_like(x1+x2),
    domain=np.array([[0, 1], [0, 1]]))
eikonal.qEP = args.qEP
eikonal.sampled_pts(1000, 200, sampled_type='grid')
Nd = eikonal.X_domain.shape[0]
eikonal.Gram_matrix(Gaussian_kernel(sigma=0.2), {'t': 'adaptive', 'v': 1e-5})
eikonal.solution = torch.zeros(3*Nd)

if args.opt == 'LBFGS':
    eikonal.BFGS_method(max_iter=args.max_iter)
elif args.opt == 'GN':
    assert(eikonal.qEP == 2.0)
    eikonal.GN_method(max_iter=args.max_iter)
else:
    raise ValueError('Invalid optimizer!')

from Cole_Hopf_Eikonal import solve_Eikonal
diff = eikonal.solution[3*Nd:4*Nd].numpy() - solve_Eikonal(32, args.eps)
sys.stderr.write(f'L1diff = {np.abs(diff).sum()}\n')
sys.stderr.write(f'L2diff = {np.square(diff).sum()}\n')
sys.stderr.write(f'MXdiff = {np.abs(diff).max()}\n')
eikonal.plot_solution().write_html(f'html/{name}.html')