import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')

import torch
from eikonal.eikonal_PDE import Eikonal
from eikonal.eikonal_CH_transform import solve_Eikonal

from pinn import PINN, solve
import plotly.graph_objects as go


def loss(self:Eikonal, model:PINN):
    """ loss function for Eikonal PDE """
    mse = torch.nn.MSELoss()
    u = model(self.X_domain)
    grad_u_norm = model.gradients(u, self.X_domain).square().sum(dim=1)
    Lap_u = model.gradients(u, self.X_domain, order=2).sum(dim=1)
    residual_domain = mse(grad_u_norm - self.eps * Lap_u, self.rhs)
    residual_boundary = mse(model(self.X_boundary).squeeze(), self.bdy)
    return residual_boundary*10 + residual_domain


def main(args):
    """ PDE definition for Eikonal equation """
    eikonal = Eikonal(
        eps=0.1,
        bdy_g=lambda x: torch.zeros(x.shape[0]),
        rhs_f=lambda x: torch.ones(x.shape[0]),
        domain=torch.tensor([[0, 1], [0, 1]])
    )
    eikonal.loss = loss

    """ solver configuration """
    n = 24  # mesh refinement level for spacial discretization (x, y)
    config = dict(
        project="Diff_QEP",
        name=f"E-0-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=eikonal.__class__.__name__,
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
        shape=(n, n),
        N_train=((n+1)**2, 100),
        N_test=((n+1)**2, 100),
        pde=eikonal.to_dict(),
        loss=inspect.getsource(loss),
        truth=solve_Eikonal(n, eikonal.eps).tolist(),
        summary={}
    )
    
    
    solution = solve(eikonal, config).detach().squeeze()
    truth = torch.tensor(config['truth'])
    diff = solution - truth
    go.Figure(data=[
        go.Surface(
            x=eikonal.X_domain[:,0].reshape(config['shape']),
            y=eikonal.X_domain[:,1].reshape(config['shape']),
            z=truth.reshape(config['shape']),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=eikonal.X_domain[:,0],
            y=eikonal.X_domain[:,1],
            z=solution,
            mode='markers', name=config['name']),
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
    ).write_html(f'html/{config["group"]}/{config["id"]}.html', include_plotlyjs='cdn',
                 full_html=False, div_id=f'{config["name"]}-{config["train_iter"]}')
    config['summary']['RL2'] = (diff.square().sum() / truth.square().sum()).sqrt()
    config['summary']['RL1'] = (diff.abs().sum() / truth.abs().sum())
    config['summary']['RLI'] = (diff.abs().max() / truth.abs().max())
    print(f"RL1: {config['summary']['RL1']}",
          f"RL2: {config['summary']['RL2']}",
          f"RLI: {config['summary']['RLI']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation Physics-Informed Neural Network")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)
