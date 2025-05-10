import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'test')

import torch, wandb
from nonlinear_elliptic.nl_elliptic_PDE import Nonlinear_Elliptic

from pinn import PINN, solve
import plotly.graph_objects as go

def loss(self:Nonlinear_Elliptic, model:PINN):
    """ loss function for Nonlinear Elliptic PDE """
    mse = torch.nn.MSELoss()
    u = model(self.X_domain)
    Lap_u = model.gradients(u, self.X_domain, order=2).sum(dim=1)
    residual = mse(u.squeeze().pow(self.m) - Lap_u, self.rhs)
    # regression = mse(model(self.X_boundary).squeeze(), self.bdy)
    return residual

def forward(self, x:torch.Tensor) -> torch.Tensor:
    nn_out = self.layers(x)
    dist_bdy = torch.min(x[:, 0] * (1 - x[:, 0]), x[:, 1] * (1 - x[:, 1]))
    return (nn_out.squeeze() * dist_bdy.detach()).unsqueeze(1)
    # hard constraint https://doi.org/10.1137/21M1397908

def main(args):
    pass
    """ PDE definition for Nonlinear Elliptic equation """
    truth = lambda x: torch.sin(torch.pi*x).prod(-1)\
                + 4 * torch.sin(4*torch.pi*x).prod(-1)
    nl_elliptic = Nonlinear_Elliptic(
        alpha=1.0,
        m=3.0,
        bdy_g=lambda x: torch.zeros(x.shape[0]),
        rhs_f=lambda x: (1.0 * truth(x).pow(1.0) \
                + 2 * torch.pi**2 * (torch.sin(torch.pi*x).prod(-1)\
                + 64 * torch.sin(4*torch.pi*x).prod(-1))),
        domain=torch.tensor([[0, 1], [0, 1]])
    )
    nl_elliptic.loss = loss

    """ solver configuration """
    n = 24
    run = wandb.init(
        project="Diff_QEP",
        name=f"N-0-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=nl_elliptic.__class__.__name__,
        config=dict(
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
            pde=nl_elliptic.to_dict(),
            loss=inspect.getsource(loss),
            forward=inspect.getsource(forward),
            truth=truth(torch.cartesian_prod(
                torch.linspace(0, 1, n+2)[1:-1],
                torch.linspace(0, 1, n+2)[1:-1]
            )).numpy().tolist()
        )
    )
    solution = solve(nl_elliptic, run).detach().squeeze()
    truth = torch.tensor(run.config.truth)
    diff = solution - truth
    go.Figure(data=[
        go.Surface(
            x=nl_elliptic.X_domain[:,0].reshape(run.config.shape),
            y=nl_elliptic.X_domain[:,1].reshape(run.config.shape),
            z=truth.reshape(run.config.shape),
            opacity=0.5, name='truth'),
        go.Scatter3d(
            x=nl_elliptic.X_domain[:,0],
            y=nl_elliptic.X_domain[:,1],
            z=solution,
            mode='markers', name=run.name),
        go.Scatter3d(
            x=nl_elliptic.X_domain[:,0],
            y=nl_elliptic.X_domain[:,1],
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
    run.summary['RL1'] = (diff.abs().sum() / truth.abs().sum())
    run.summary['RLI'] = (diff.abs().max() / truth.abs().max())
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nonlinear Elliptic PDE")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    args = parser.parse_args()
    main(args)