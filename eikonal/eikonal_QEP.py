import torch, numpy as np
import argparse, os, sys

torch.set_default_dtype(torch.float64)

from eikonal_PDE import Eikonal
from eikonal_CH_transform import solve_Eikonal

sys.path.insert(0, 'src')
from qEPsolver import Config, solve

sys.path.insert(0, 'util')
from database import ResultsDB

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
        seed=args.seed,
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
    solution_table = solve(eikonal, config)
    # Save solution table to file
    job_id = os.getenv("SLURM_JOB_ID", "0")
    np.save(f'data/Eikonal/{job_id}.npy', solution_table.numpy())

    truth = torch.from_numpy(solve_Eikonal(n, eps))
    diff = truth - solution_table[:n*n, 2]
    metrics = {
        'L1': diff.abs().mean().item(),
        'MSE': diff.square().mean().item(),
        'Linf': diff.abs().max().item()
    }
    print(f"{metrics['L1']}, {metrics['MSE']}, {metrics['Linf']}", file=sys.stderr)
    # Save metrics to database
    try:
        db = ResultsDB('db/Eikonal.db')
        db.init('Eikonal')
        db.insert('Eikonal', {
            "id": int(job_id) if job_id.isdigit() else 0,
            'seed': args.seed,
            'qEP': args.qEP,
            **metrics,
        })
        db.close()
    except Exception as e:
        print(f"Database error: {e}", file=sys.stderr)
        if db.conn:
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation with Q-Exponential Process")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    args = parser.parse_args()
    main(args)
