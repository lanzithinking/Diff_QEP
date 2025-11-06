import argparse, os, sys
import torch

torch.set_default_dtype(torch.float64)

from nl_elliptic_PDE import Nonlinear_Elliptic
import plotly.graph_objects as go

sys.path.insert(0, 'src')
from qEPsolver import solve, QEPsolver

# Custom QEPsolver.forward to exclude mixed derivative terms
import gpytorch
from linear_operator.operators import CatLinearOperator

def forward(self, x):
    n, d = x.shape
    mean_x = self.mean_module(x)    # n x (2d+1)
    covar_x = self.covar_module(x)  # n x (2d+1) x (2d+1)
    mean_x = torch.cat([mean_x[:, :1], mean_x[:, (1+d):]], dim=1)
    covar_x = CatLinearOperator(covar_x[:n], covar_x[n*(1+d):])
    covar_x = CatLinearOperator(covar_x[:, :n], covar_x[:, n*(1+d):], dim=1)
    return gpytorch.distributions.MultitaskMultivariateQExponential(
        mean_x, covar_x, power=self.likelihood.power, interleaved=False)


def main(args):
    """PDE definition for Nonlinear Elliptic equation"""
    truth = lambda x: torch.sin(torch.pi*x).prod(-1) +\
        4 * torch.sin(4*torch.pi*x).prod(-1)
    nle = Nonlinear_Elliptic(
        alpha=1.0,
        m=3,
        bdy_g = lambda x: torch.zeros(x.shape[0]),
        rhs_f = lambda x: truth(x).pow(3) + 2*torch.pi**2 *\
            (torch.sin(torch.pi*x).prod(-1)+64*torch.sin(4*torch.pi*x).prod(-1)),
        domain = torch.tensor([[0, 1], [0, 1]])
    )
    
    """solver configuration"""
    n = 24  # mesh refinement level for spacial discretization (x, y)
    config = dict(
        project="Diff_QEP",
        name=f"N-{args.qEP}-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=nle.__class__.__name__,
        power=args.qEP,
        seed=args.seed,
        num_inducing=256,
        constraints_interval=(1e-2, 1),
        lengthscale=[0.5, 0.5],
        noise=0.1,
        lr=1e-2,
        train_iter=5001,
        shape=(n, n),
        N_train=((n+1)**2, 100),
        N_test=((n+1)**2, 100),
        summary={},
    )
    nle.sampled_pts(*config['N_train'])
    config['truth'] = truth(nle.X_domain).tolist()
    setattr(QEPsolver, 'forward', forward)
    solution = solve(nle, config).detach().cpu().flatten()
    truth = torch.tensor(config['truth'])
    diff = solution - truth
    go.Figure(data=[
        go.Surface(
            x=nle.X_domain[:,0].reshape(config['shape']),
            y=nle.X_domain[:,1].reshape(config['shape']),
            z=truth.reshape(config['shape']),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=nle.X_domain[:,0],
            y=nle.X_domain[:,1],
            z=solution,
            mode='markers', name=config['name']),
        go.Scatter3d(
            x=nle.X_domain[:,0],
            y=nle.X_domain[:,1],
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
    parser = argparse.ArgumentParser("Solve Nonlinear Elliptic equation with Q-Exponent Process")
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--qEP', type=float, default=2.0, help='Power parameter for the Q-Exponential Process')
    args = parser.parse_args()
    main(args)
