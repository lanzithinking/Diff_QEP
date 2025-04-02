import sys, torch, numpy as np
import argparse

torch.set_default_dtype(torch.float64)
sys.path.insert(0, 'src')

from eikonal_PDE import Eikonal
from qEPsolver import Config, solve

def loss(model, mll):
    output = model(model.pde.X_db)
    return -mll(output, None).sum()

def main(args):
    """PDE definition for Eikonal equation"""
    eps = .1
    bdy_g = lambda x: torch.zeros(x.shape[0])
    rhs_f = lambda x: torch.ones(x.shape[0])
    domain = torch.tensor([[0, 1], [0, 1]])
    eikonal = Eikonal(eps, bdy_g, rhs_f, domain)
    
    """solver configuration"""
    n = 29  # mesh refinement level for spacial discretization (x, y)
    config = Config(
        seed=2025,
        lr=1e-2,
        train_iter=501,
        power=args.qEP,
        noise=0.1,
        output_dims=5,  # u, u_x, u_y, u_xx, u_yy
        num_inducing=256,
        N_train=(625, 100),
        N_test=((n+1)**2, 100),
        loss=loss,
        likelihood={"noise": 0.1},
    )
    solution = solve(eikonal, config).reshape(n, n).numpy()
    np.save(f'data/Eikonal/{args.job_id}.npy', solution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation with Q-Exponential Process")
    parser.add_argument("--job_id", type=int, default=0, help="Job ID for saving the output")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    args = parser.parse_args()
    main(args)