import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'test')

import torch, wandb
from eikonal.eikonal_PDE import Eikonal
from eikonal.eikonal_CH_transform import solve_Eikonal

from pinn import PINN, solve
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
    run = wandb.init(
        project="Diff_QEP",
        name=f"E-0-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=eikonal.__class__.__name__,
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
            shape=(n, n),
            N_train=((n+1)**2, 100),
            N_test=((n+1)**2, 100),
            pde=eikonal.to_dict(),
            loss=inspect.getsource(loss),
            truth=solve_Eikonal(n, eikonal.eps).tolist()
        )
    )
    solution = solve(eikonal, run).detach().squeeze()
    diff = (solution - torch.tensor(run.config.truth))
    run.summary["solution"] = diff.numpy().tolist()
    run.summary['RL2'] = (diff.square().sum() /
        torch.tensor(run.config.truth).square().sum()).sqrt()
    run.summary['MAE'] = diff.abs().mean()
    run.summary['MSE'] = diff.square().mean()
    run.summary['MAX'] = diff.abs().max()

    fig = make_subplots(rows=1, cols=2,
            subplot_titles=['solution', 'error'],
            horizontal_spacing=0.15)
    fig.add_trace(
        go.Contour(
            x=torch.linspace(*eikonal.domain[0], n+2)[1:-1],
            y=torch.linspace(*eikonal.domain[1], n+2)[1:-1],
            z=solution.reshape(run.config.shape).T,
            name=run.name, colorscale='Viridis',
            colorbar=dict(x=0.425, len=1, thickness=10)),
        row=1, col=1)
    fig.add_trace(
        go.Contour(
            x=torch.linspace(*eikonal.domain[0], n+2)[1:-1],
            y=torch.linspace(*eikonal.domain[1], n+2)[1:-1],
            z=diff.reshape(run.config.shape).T,
            name='error', colorscale='jet',
            colorbar=dict(x=1.0, len=1, thickness=10)),
        row=1, col=2)
    fig.update_layout(
        margin=dict(l=0, r=0, t=20, b=0),
        coloraxis_showscale=True,
    )

    fig.update_xaxes(title_text=eikonal.vars[0], range=[eikonal.domain[0][0], eikonal.domain[0][1]], title_standoff=1, row=1, col=1)
    fig.update_xaxes(title_text=eikonal.vars[0], range=[eikonal.domain[0][0], eikonal.domain[0][1]], title_standoff=1, row=1, col=2)
    fig.update_yaxes(title_text=eikonal.vars[1], range=[eikonal.domain[1][0], eikonal.domain[1][1]], title_standoff=1, row=1, col=1)
    fig.update_yaxes(title_text=eikonal.vars[1], range=[eikonal.domain[1][0], eikonal.domain[1][1]], title_standoff=1, row=1, col=2)

    fig.write_html(f'html/Eikonal/{run.id}.html', include_plotlyjs='cdn',
                  full_html=False, div_id=run.name)
    run.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation Physics-Informed Neural Network")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)
