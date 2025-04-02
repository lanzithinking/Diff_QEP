import sys, torch, numpy as np
import argparse

torch.set_default_dtype(torch.float64)
sys.path.insert(0, 'src')
sys.path.insert(0, 'GPyTorch')

from elliptic_PDE import Nonlinear_Elliptic
from qEPsolver import Config, solve
import gpytorch
from linear_operator.operators import DiagLinearOperator, CatLinearOperator


def loss(model, mll):
    output = model(model.pde.X_db)
    mean, var = model.pde.lhs(output.mean, output.variance)
    return -mll(
        gpytorch.distributions.MultivariateQExponential(
            mean, DiagLinearOperator(var), power=output.power),
            torch.cat([model.pde.rhs, model.pde.bdy], -1)
        ).sum()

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
    """ PDE definition for nonlinear elliptic equation """
    alpha = 1.0
    m = 3
    truth = lambda x: torch.sin(torch.pi*x).prod(-1) +\
         4 * torch.sin(4*torch.pi*x).prod(-1)
    bdy_g = lambda x: torch.zeros(x.shape[0])
    rhs_f = lambda x: alpha * truth(x).pow(m) + 2 * torch.pi**2 *\
        (torch.sin(torch.pi*x).prod(-1) + 64 * torch.sin(4*torch.pi*x).prod(-1))
    domain = torch.tensor([[0, 1], [0, 1]])
    nle = Nonlinear_Elliptic(alpha, m, bdy_g, rhs_f, domain)

    """ solver configuration """
    n = 30
    config = Config(
        seed=2025,
        lr=1e-2,
        train_iter=501,
        power=args.qEP,
        noise=0.1,
        output_dims=3,  # u, u_xx, u_yy
        num_inducing=256,
        N_train=(625, 100),
        N_test=(n**2, 100),
        loss=loss,
        forward=forward,
        likelihood={
            "noise": 0.1,
            "constraint_interval": (1e-2, 1.0)
        },
    )
    solution = solve(nle, config).reshape(n, n).numpy()
    np.save(f'data/Nonlinear_elliptic/{args.job_id}.npy', solution)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Nonlinear Elliptic equation with Q-Exponential Process")
    parser.add_argument("--job_id", type=int, default=0, help="Job ID for saving the output")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    args = parser.parse_args()
    main(args)