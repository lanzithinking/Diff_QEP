"Solve PDE with Q-Exponential Process"

import sys, torch, types

torch.set_default_dtype(torch.float64)

sys.path.insert(0, 'GPyTorch')
import gpytorch

class QEPsolver(gpytorch.models.ApproximateGP):
    def __init__(self, power, pde, num_inducing=256, likelihood=None):
        self.power = power
        self.pde = pde

        inducing_points = self.pde.X_db[torch.randperm(self.pde.X_db.shape[0])[:num_inducing]]
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            num_inducing_points=num_inducing,
            batch_shape=torch.Size([likelihood.num_tasks]),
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
            ard_num_dims=self.pde.domain.ndim, eps=1.0e-4, interleaved=False)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
        self.covar_module.base_kernel.register_constraint("raw_lengthscale",
                                        gpytorch.constraints.Interval(1e-2, 1))
        self.likelihood = likelihood

    def forward(self, x):
        mean_x = self.mean_module(x)    # ... x N(2D+1)
        covar_x = self.covar_module(x)  # ... x N(2D+1) x N(2D+1)
        return gpytorch.distributions.MultitaskMultivariateQExponential(
            mean_x, covar_x, power=self.power, interleaved=False)
    
    def predict(self, x):
        with torch.no_grad():
            output = self(x)
            if type(self.likelihood) is gpytorch.likelihoods.QExponentialLikelihood:
                output = output.to_data_uncorrelated_dist()
            predictions = self.likelihood(output)
            m, v = predictions.mean, predictions.variance
            if m.ndim == 3: m = m.mean(0)
            if v.ndim == 3: v = v.mean(0)
        return m, v

from dataclasses import dataclass
from typing import Tuple, List, Callable, Optional

@dataclass
class Config:
    seed: int
    lr: float
    train_iter: int
    power: float                # q of Q-Exponential
    noise: float
    output_dims: int
    num_inducing: int
    N_train: Tuple[int, int]   # N_domain, N_boundary
    N_test: Tuple[int, int]    # N_domain, N_boundary
    likelihood: dict
    forward: Optional[Callable] = None
    loss: Optional[Callable] = None
    lengthscale: Optional[List[float]] = None

def solve(pde, config: Config):
    print(config, file=sys.stderr)
    torch.manual_seed(config.seed)
    pde.sampled_pts(*config.N_train)

    if config.likelihood.get("noise_constraint") is None:
        # For Eikonal PDE
        likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(
                num_tasks=config.output_dims, power=config.power)
        likelihood.expected_log_prob =\
            lambda _, input: -pde.loss(input.mean, None, input.power)[0]
    else:
        # For Burger PDE
        noise_constraint = config.likelihood.get(
            "noise_constraint", 
            gpytorch.constraints.Interval(1e-2, 1.0)
        )
        likelihood = gpytorch.likelihoods.QExponentialLikelihood(
            power=config.power,
            noise_constraint=noise_constraint
        )
        # TODO: likelihood.num_tasks not assigned
    likelihood.noise = torch.tensor(config.likelihood.get("noise", 0.1))

    model = QEPsolver(config.power, pde, config.num_inducing,
                      likelihood=likelihood)
    if config.forward is not None:
        model.forward = types.MethodType(config.forward, model)
    if config.lengthscale is not None:
        model.covar_module.base_kernel.lengthscale = torch.tensor(config.lengthscale)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    mll = gpytorch.mlls.VariationalELBO(model.likelihood, model,
                                num_data=model.pde.X_db.shape[0])
    
    for iter in range(config.train_iter):
        optimizer.zero_grad()
        with gpytorch.settings.cholesky_jitter(double_value=1e-6):
            loss = config.loss(model, mll)
        loss.backward()
        print(f"{iter},{loss.item()},"
            f"{model.covar_module.base_kernel.lengthscale.squeeze()[0].mean()},"
            f"{model.covar_module.base_kernel.lengthscale.squeeze()[1].mean()},"
            f"{model.likelihood.noise.item()}", file=sys.stderr)
        optimizer.step()

    model.eval()
    pde.sampled_pts(*config.N_test)

    with gpytorch.settings.fast_pred_var():
        m, v = model.predict(pde.X_db)

    return pde.extract_solution(m)[0][0]