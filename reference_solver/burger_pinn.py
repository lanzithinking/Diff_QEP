import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')

import torch
from burger.burger_PDE import Burger
from burger.burger_CH_transform import solve_Burgers

from pinn import PINN, solve
import plotly.graph_objects as go


def loss(self:Burger, model:PINN):
    """ loss function for Burger PDE """
    mse = torch.nn.MSELoss()
    u = model(self.X_domain)
    u_x, u_t = model.gradients(u, self.X_domain).T
    u_xx = model.gradients(u, self.X_domain, order=2)[:, 0]
    residual_domain = mse(u_t + self.alpha * u.squeeze() * u_x - self.nu * u_xx, self.rhs)
    residual_boundary = mse(model(self.X_boundary).squeeze(), self.bdy)
    return residual_boundary*10 + residual_domain


def main(args):
    """ PDE definition for Burger equation """
    burger = Burger(
        alpha=1.0, nu=0.1,
        bdy_g=lambda x: -torch.sin(torch.pi * x[:, 0])\
            *(x[:,-1]==0) + 0*(x[:,0]==1) + 0*(x[:,0]==-1),
        rhs_f=lambda x: torch.zeros(x.shape[0]),
        domain=torch.tensor([[-1, 1], [0, 1]])
    )
    burger.loss = loss

    """ solver configuration """
    n = 24  # mesh refinement level for spacial discretization (x, y)
    config = dict(
        project="Diff_QEP",
        name=f"B-0-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=burger.__class__.__name__,
        power=0,
        seed=args.seed,
        lr=1e-3,
        hyperparams={
            'depth': 5,
            'width': 200,
            'in_features': 2,
            },
        train_iter=5001,
        save_freq=1000,
        shape=(n, n+1),
        N_train=((n+1)**2, 100),
        N_test=((n+1)**2, 100),
        pde=burger.to_dict(),
        loss=inspect.getsource(loss),
        truth=solve_Burgers(n, burger.nu)[2, 1:-1, 1:].flatten().tolist(),
        summary={}
    )


    solution = solve(burger, config).detach().squeeze()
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
                xanchor="left", yanchor="top"),
        )
    ).write_html(f'html/{config["group"]}/{config["id"]}.html', include_plotlyjs='cdn',
                 full_html=False, div_id=f'{config["name"]}-{config["train_iter"]}')
    config['summary']['RL2'] = (diff.square().sum() / truth.square().sum()).sqrt()
    config['summary']['RL1'] = (diff.abs().sum() / truth.abs().sum())
    config['summary']['RLI'] = (diff.abs().max() / truth.abs().max())
    print(f"RL1: {config['summary']['RL1']}",
          f"RL2: {config['summary']['RL2']}",
          f"RLI: {config['summary']['RLI']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Burger equation Physics-Informed Neural Network")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)
