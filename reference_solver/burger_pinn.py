import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'test')

import torch, wandb
from burger.burger_PDE import Burger
from burger.burger_CH_transform import solve_Burgers

from pinn import PINN, solve
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
    n = 24
    run = wandb.init(
        project="Diff_QEP",
        name=f"B-0-{args.seed}",
        id=os.getenv("SLURM_JOB_ID"),
        group=burger.__class__.__name__,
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
            shape=(n, n+1),
            N_train=((n+1)**2, 100),
            N_test=((n+1)**2, 100),
            pde=burger.to_dict(),
            loss=inspect.getsource(loss),
            truth=solve_Burgers(n, burger.nu)[2, 1:-1, 1:].flatten().tolist()
        )
    )
    solution = solve(burger, run).detach().squeeze()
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
            x=torch.linspace(*burger.domain[0], n+2)[1:-1],
            y=torch.linspace(*burger.domain[1], n+2)[1:],
            z=solution.reshape(run.config.shape).T,
            zmin=-1, zmax=1,
            name=run.name, colorscale='Viridis',
            colorbar=dict(x=0.425, len=1, thickness=10)),
        row=1, col=1)
    fig.add_trace(
        go.Contour(
            x=torch.linspace(*burger.domain[0], n+2)[1:-1],
            y=torch.linspace(*burger.domain[1], n+2)[1:],
            z=diff.reshape(run.config.shape).T,
            name='error', colorscale='jet',
            colorbar=dict(x=1.0, len=1, thickness=10)),
        row=1, col=2)
    fig.update_layout(
        margin=dict(l=0, r=0, t=20, b=0),
        coloraxis_showscale=True,
    )

    fig.update_xaxes(title_text=burger.vars[0], range=[burger.domain[0][0], burger.domain[0][1]], title_standoff=1, row=1, col=1)
    fig.update_xaxes(title_text=burger.vars[0], range=[burger.domain[0][0], burger.domain[0][1]], title_standoff=1, row=1, col=2)
    fig.update_yaxes(title_text=burger.vars[1], range=[burger.domain[1][0], burger.domain[1][1]], title_standoff=1, row=1, col=1)
    fig.update_yaxes(title_text=burger.vars[1], range=[burger.domain[1][0], burger.domain[1][1]], title_standoff=1, row=1, col=2)

    fig.write_html(f'html/Burger/{run.id}.html', include_plotlyjs='cdn',
                  full_html=False, div_id=run.name)
    run.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Burger's equation Physics-Informed Neural Network")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)
