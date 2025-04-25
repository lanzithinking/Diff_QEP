import argparse, os, sys
import torch, wandb

torch.set_default_dtype(torch.float64)

from burger_PDE import Burger
from burger_CH_transform import solve_Burgers
import plotly.graph_objects as go

sys.path.insert(0, 'src')
from qEP_NGD import solve

def main(args):
    """PDE definition for Burgers equation"""
    alpha = 1.0
    nu = 0.02
    bdy_g = lambda x: -torch.sin(torch.pi * x[:, 0])\
        *(x[:,-1]==0) + 0*(x[:,0]==1) + 0*(x[:,0]==-1)
    rhs_f = lambda x: torch.zeros(x.shape[0])
    domain = torch.tensor([[-1, 1], [0, 1]])
    burger = Burger(alpha, nu, bdy_g, rhs_f, domain)

    """solver configuration"""
    n = 24
    run = wandb.init(
        project="Diff_QEP",
        name=f"B-{args.qEP}-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=burger.__class__.__name__,
        config=dict(
            power=args.qEP,
            seed=args.seed,
            num_inducing=256,
            lengthscale=[.2, .5],   # likelihood
            noise=0.05,             # likelihood
            vngd_lr=1e-2,           # optimizer NGD
            hyper_lr=1e-3,          # optimizer hyperparameters
            train_iter=1001,
            shape=(n, n+1),
            N_train=((n+1)**2, 100),
            N_test=((n+1)**2, 100),
            pde=burger.to_dict(),
            truth=solve_Burgers(n, nu)[2, 1:-1, 1:].flatten().tolist()
        )
    )
    solution = solve(burger, run).detach().cpu().flatten()
    diff = solution - torch.tensor(run.config.truth)
    go.Figure(data=[
        go.Surface(
            x=burger.X_domain[:,0].reshape(run.config.shape),
            y=burger.X_domain[:,1].reshape(run.config.shape),
            z=torch.tensor(run.config.truth).reshape(run.config.shape),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=burger.X_domain[:,0],
            y=burger.X_domain[:,1],
            z=solution,
            mode='markers', name=f'{args.qEP}-{args.seed}'),
        go.Scatter3d(
            x=burger.X_domain[:,0],
            y=burger.X_domain[:,1],
            z=diff.flatten(),
            mode='markers', name='diff'),
    ],
        layout=go.Layout(
            legend=dict(
                x=0, y=1, orientation="h",
                xanchor="left", yanchor="top",
            ),
        )
    ).write_html(f'html/Burger/{run.id}.html', include_plotlyjs='cdn', full_html=False)
    run.summary['RL2'] = (diff.square().sum() / torch.tensor(run.config.truth).square().sum()).sqrt()
    run.summary['MAE'] = diff.abs().mean()
    run.summary['MSE'] = diff.square().mean()
    run.summary['MAX'] = diff.abs().max()
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Burger equation with Q-Exponential Process")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)