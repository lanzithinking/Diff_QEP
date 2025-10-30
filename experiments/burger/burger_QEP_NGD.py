import argparse, os, sys
import torch

torch.set_default_dtype(torch.float64)

from burger_PDE import Burger
from burger_CH_transform import solve_Burgers
import plotly.graph_objects as go

sys.path.insert(0, 'src')
from qEP_NGD import solve

def main(args):
    """PDE definition for Burgers equation"""
    burger = Burger(
        alpha=1.0, nu=0.1,
        bdy_g = lambda x: -torch.sin(torch.pi * x[:, 0])\
            *(x[:,-1]==0) + 0*(x[:,0]==1) + 0*(x[:,0]==-1),
        rhs_f = lambda x: torch.zeros(x.shape[0]),
        domain = torch.tensor([[-1, 1], [0, 1]])
    )

    """solver configuration"""
    n = 24
    config = dict(
        project="Diff_QEP",
        name=f"B-{args.qEP}-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=burger.__class__.__name__,
        power=args.qEP,
        seed=args.seed,
        num_inducing=256,
        constraints_interval=(1e-2, 1),
        lengthscale=[.2, .5] if args.qEP>1.0 else [0.2, 0.2],
        noise=0.02,             # likelihood
        vngd_lr=1e-2,           # optimizer NGD
        hyper_lr=1e-3,          # optimizer hyperparameters
        train_iter=5001,
        shape=(n, n+1),
        N_train=((n+1)**2, 100),
        N_test=((n+1)**2, 100),
        summary={},
        truth=solve_Burgers(n, burger.nu)[2, 1:-1, 1:].flatten().tolist()
    )
    solution = solve(burger, config).detach().cpu().flatten()
    truth = torch.tensor(config['truth'])
    diff = solution - truth
    go.Figure(data=[
        go.Surface(
            x=burger.X_domain[:,0].reshape(config['shape']),
            y=burger.X_domain[:,1].reshape(config['shape']),
            z=truth.reshape(config['shape']),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=burger.X_domain[:,0],
            y=burger.X_domain[:,1],
            z=solution,
            mode='markers', name=config['name']),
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
    ).write_html(f'html/{config["group"]}/{config["id"]}.html', include_plotlyjs='cdn',
                 full_html=False, div_id=f'{config["name"]}-{config["train_iter"]}')
    config['summary']['RL2'] = (diff.square().sum() / truth.square().sum()).sqrt()
    config['summary']['RL1'] = diff.abs().sum() / truth.abs().sum()
    config['summary']['RLI'] = diff.abs().max() / truth.abs().max()
    print(f"RL1: {config['summary']['RL1']}",
          f"RL2: {config['summary']['RL2']}",
          f"RLI: {config['summary']['RLI']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Burger equation with Q-Exponential Process")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)