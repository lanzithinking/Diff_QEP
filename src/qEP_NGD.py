"Solve PDE with Q-Exponential Process"

import os, sys
import torch, pandas as pd

torch.set_default_dtype(torch.float64)

sys.path.insert(0, 'GPyTorch')
import gpytorch
from linear_operator.operators import DiagLinearOperator
from PDEbase import PDE

class QEPsolver(gpytorch.models.ApproximateGP):
    def __init__(self, power:float, pde:PDE, num_inducing:int):
        self.power = torch.tensor(power)
        self.pde = pde

        inducing_points = torch.rand(num_inducing, self.pde.domain.ndim)\
            * self.pde.domain.diff(dim=1).squeeze() + self.pde.domain[:,0]
        
        variational_distribution = gpytorch.variational.NaturalVariationalDistribution(
            num_inducing_points=num_inducing,
            batch_shape=torch.Size([pde.num_u_diff]),
            power=self.power
        )

        variational_strategy = gpytorch.variational.MultitaskVariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True
        )

        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.LinearMeanGradGrad(self.pde.domain.ndim)
        self.base_kernel = gpytorch.kernels.Matern52KernelGradGrad(
            ard_num_dims=self.pde.domain.ndim,
            eps=1e-4, interleaved=False)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)

        
    def forward(self, x):
        n = x.shape[-2]
        mean_x = self.mean_module(x)[..., :-1]
        covar_x = self.covar_module(x)[..., :-n, :-n]
        return gpytorch.distributions.MultitaskMultivariateQExponential(
            mean_x, covar_x, power=self.power, interleaved=False)

    def predict(self, x, likelihood):
        raise DeprecationWarning
        with torch.no_grad():
            output = self(x)
            if type(likelihood) is gpytorch.likelihoods.QExponentialLikelihood:
                output = output.to_data_independent_dist()
            predictions = likelihood(output)
            m = predictions.mean
            v = predictions.variance
            if m.ndim == 3: m = m.mean(0)
            if v.ndim == 3: v = v.mean(0)
        return m, v


def solve(pde:PDE, config:dict)->torch.Tensor:
    os.makedirs(f'csv/{config['group']}', exist_ok=True)
    os.makedirs(f'html/{config['group']}', exist_ok=True)

    torch.manual_seed(config['seed'])

    pde.sampled_pts(*config['N_train'])

    likelihood = gpytorch.likelihoods.QExponentialLikelihood(
        power=torch.tensor(config['power']),
        noise_constraint=gpytorch.constraints.Interval(*config['constraints_interval'])
    )
    likelihood.noise = torch.tensor(config['noise'])
    model = QEPsolver(config['power'], pde, config['num_inducing'])
    model.covar_module.base_kernel.register_constraint("raw_lengthscale",
        gpytorch.constraints.Interval(*config['constraints_interval'])
    )
    model.covar_module.base_kernel.lengthscale = torch.tensor(config['lengthscale'])

    config['summary']['params'] = torch.nn.utils.parameters_to_vector(model.parameters()).numel()

    model.train()
    likelihood.train()

    variational_ngd_opt = gpytorch.optim.NGD(model.variational_parameters(),
                                num_data=model.pde.X_db.shape[0], lr=config['vngd_lr'])
    hyperparameter_opt = torch.optim.Adam([
        {'params': model.hyperparameters()},
        {'params': likelihood.parameters()},
    ], lr=config['hyper_lr'])

    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=model.pde.X_db.shape[0])

    truth = torch.tensor(config['truth'])
    norms = [ truth.abs().max(), truth.abs().sum(), truth.square().sum() ]
    df = pd.DataFrame(index=range(config['train_iter']),
        columns=[ 'power', 'seed', 'loss', 'noise', 'RL2', 'RL1', 'RLI' ])
    df['power'] = config['power']
    df['seed'] = config['seed']

    for step in range(config['train_iter']):
        variational_ngd_opt.zero_grad()
        hyperparameter_opt.zero_grad()

        with gpytorch.settings.cholesky_jitter(double_value=1e-4):
            output = model(model.pde.X_db)
            u0 = output.mean.detach().clone()
            linrz = None
            m, v = model.pde.propagate_distribution(output.mean, output._covar,
                                    u0, linrz, model.base_kernel._interleaved)
            loss = -mll(gpytorch.distributions.MultivariateQExponential(m,
                            DiagLinearOperator(v.diagonal()), power=output.power),
                        torch.cat([model.pde.rhs, model.pde.bdy], dim=-1)).sum()
        solution = pde.extract_solution(output.mean, None)[0][0].detach()
        diff = (solution - truth).reshape(config['shape'])
        loss.backward()
        variational_ngd_opt.step()
        hyperparameter_opt.step()
        df.loc[step, 'loss'] = loss.item()
        df.loc[step, 'noise'] = likelihood.noise.item()
        df.loc[step, 'RL2'] = (diff.square().sum() / norms[2]).sqrt().item()
        df.loc[step, 'RL1'] = (diff.abs().sum() / norms[1]).item()
        df.loc[step, 'RLI'] = (diff.abs().max() / norms[0]).item()
        row = df.loc[step]
        print(f"step={step},", ", ".join(f"{k}={row[k]}" for k in df.columns))
    
    model.eval()
    likelihood.eval()

    m, v = output.mean, output.variance
    
    return pde.extract_solution(m, v)[0][0].detach()
