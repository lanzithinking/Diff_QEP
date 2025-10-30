import argparse, os, sys
import torch, wandb

torch.set_default_dtype(torch.float64)

from eikonal_PDE import Eikonal
from eikonal_CH_transform import solve_Eikonal
import plotly.graph_objects as go

sys.path.insert(0, 'src')
from qEPsolver import solve


def main(args):
    """PDE definition for Eikonal equation"""
    eikonal = Eikonal(
        eps=0.1,
        bdy_g = lambda x: torch.zeros(x.shape[0]),
        rhs_f = lambda x: torch.ones(x.shape[0]),
        domain = torch.tensor([[0, 1], [0, 1]])
    )
    
    """solver configuration"""
    n = 24  # mesh refinement level for spacial discretization (x, y)
    run = wandb.init(
        project="Diff_QEP",
        name=f"E-{args.qEP}-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=eikonal.__class__.__name__,
        config=dict(
            power=args.qEP,
            seed=args.seed,
            num_inducing=256,
            constraints_interval=(1e-2, 1),
            lengthscale=[0.5, 0.5],
            noise=0.1,
            lr=1e-2,
            train_iter=5001,
            save_freq=10,
            shape=(n, n),
            N_train=((n+1)**2, 100),
            N_test=((n+1)**2, 100),
            pde=eikonal.to_dict(),
            truth=solve_Eikonal(n, eikonal.eps).tolist()
        )
    )
    solution = solve(eikonal, run).detach().cpu().flatten()
    truth = torch.tensor(run.config.truth)
    diff = solution - truth
    go.Figure(data=[
        go.Surface(
            x=eikonal.X_domain[:,0].reshape(run.config.shape),
            y=eikonal.X_domain[:,1].reshape(run.config.shape),
            z=truth.reshape(run.config.shape),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=eikonal.X_domain[:,0],
            y=eikonal.X_domain[:,1],
            z=solution,
            mode='markers', name=run.name),
        go.Scatter3d(
            x=eikonal.X_domain[:,0],
            y=eikonal.X_domain[:,1],
            z=diff.flatten(),
            mode='markers', name='diff'),
    ],
        layout=go.Layout(
            legend=dict(
                x=0, y=1, orientation="h",
                xanchor="left", yanchor="top",
            ),
        )
    ).write_html(f'html/{run.group}/{run.id}.html', include_plotlyjs='cdn',
                 full_html=False, div_id=f'{run.name}-{run.config.train_iter}')
    run.summary['RL2'] = (diff.square().sum() / truth.square().sum()).sqrt()
    run.summary['RL1'] = diff.abs().sum() / truth.abs().sum()
    run.summary['RLI'] = diff.abs().max() / truth.abs().max()
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation with Q-Exponential Process")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    args = parser.parse_args()
    main(args)
