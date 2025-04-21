import argparse, os, sys, inspect
sys.path.insert(0, 'src')
sys.path.insert(0, 'test')

import torch, wandb
from eikonal.eikonal_PDE import Eikonal
from eikonal.eikonal_CH_transform import solve_Eikonal
from pinn import PINN, solve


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
    eps = 0.1
    bdy_g = lambda x: torch.zeros(x.shape[0])
    rhs_f = lambda x: torch.ones(x.shape[0])
    domain = torch.tensor([[0, 1], [0, 1]])
    eikonal = Eikonal(eps, bdy_g, rhs_f, domain)
    eikonal.loss = loss

    """ solver configuration """
    n = 29  # mesh refinement level for spacial discretization (x, y)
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
            train_iter=10001,
            N_train=(625, 100),
            N_test=((n+1)**2, 100),
            pde=eikonal.to_dict(),
            loss=inspect.getsource(loss),
        )
    )
    solution = solve(eikonal, run).detach().cpu().squeeze()
    exact = solve_Eikonal(n, eps)
    diff = solution - exact
    run.log({"solution": wandb.Image(solution.reshape(n, n).unsqueeze(-1).numpy())})
    run.log({"diff": wandb.Image(diff.reshape(n, n).unsqueeze(-1).numpy())})
    run.summary['RL2'] = (diff.square().sum() / (exact**2).sum()).sqrt()
    run.summary['MAE'] = diff.abs().mean()
    run.summary['MSE'] = diff.square().mean()
    run.summary['MAX'] = diff.abs().max()
    run.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Eikonal equation Physics-Informed Neural Network")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    main(args)
