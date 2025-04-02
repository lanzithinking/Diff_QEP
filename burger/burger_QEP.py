import sys, torch, numpy as np
import argparse

torch.set_default_dtype(torch.float64)
sys.path.insert(0, 'src')
sys.path.insert(0, 'GPyTorch')

from burger_PDE import Burger
from qEPsolver import Config, solve
import gpytorch
from linear_operator.operators import DiagLinearOperator

def loss(model, mll):
    output = model(model.pde.X_db)
    mean, var = model.pde.lhs(output.mean, output.variance)
    return -mll(
        gpytorch.distributions.MultivariateQExponential(
            mean, DiagLinearOperator(var), power=output.power),
            torch.cat([model.pde.rhs, model.pde.bdy], -1)
        ).sum()

def forward(self, x):
    n = x.shape[-2]
    mean_x = self.mean_module(x)
    covar_x = self.covar_module(x)
    mean_x = mean_x[..., :-1]
    covar_x = covar_x[..., :-n, :-n]
    return gpytorch.distributions.MultitaskMultivariateQExponential(
        mean_x, covar_x, power=self.likelihood.power, interleaved=False)

def main(args):
    """ PDE definition for Burger equation """
    alpha = 1.0
    nu = 0.2
    rhs_f = lambda x: torch.zeros(x.shape[0])
    bdy_g = lambda x: (-torch.sin(torch.pi*x[:,:-1].squeeze()) *\
                    (x[:,-1]==0) + 0*((x[:,0]==1)+(x[:,0]==-1)))
    domain = torch.tensor([[-1, 1], [0, 1]])
    burger = Burger(alpha, nu, bdy_g, rhs_f, domain)

    """ solver configuration """
    n = 24
    config = Config(
        seed=2025,
        lr=1e-2,
        train_iter=501,
        power=args.qEP,
        noise=0.1,
        output_dims=4,  # u, u_t, u_x, u_xx
        num_inducing=256,
        N_train=((n+1)**2, 100),
        N_test=((n+1)**2, 100),
        loss=loss,
        forward=forward,
        likelihood={
            "noise": 0.05,
            "constraint_interval": (1e-2, 1.0)
        },
        lengthscale=[0.2, 0.5],
    )
    solution = solve(burger, config).reshape(n, n+1).numpy()
    np.save(f'data/Burger/{args.job_id}.npy', solution)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser("Solve Burger equation with Q-Exponential Process")
    parser.add_argument("--job_id", type=int, default=0, help="Job ID for saving the output")
    parser.add_argument("--qEP", type=float, default=2.0, help="Power parameter for the Q-Exponential Process")
    args = parser.parse_args()
    main(args)