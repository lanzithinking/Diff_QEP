"Solve PDE with Q-Exponential Process"

import os, sys, types, inspect
import torch, wandb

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

from dataclasses import dataclass, asdict
from typing import Tuple, List, Callable, Optional, Literal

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
    sample_type: Literal['grid', 'random'] = 'grid'
    pde_config: dict = None

def solve(pde, config: Config):
    config.pde_config = pde.to_dict()
    config_dict = asdict(config)
    config_dict['forward'] = inspect.getsource(
        config.forward if config.forward is not None
            else QEPsolver.forward)
    config_dict['loss'] = inspect.getsource(config.loss)
    config_dict['name'] = f"{pde.__class__.__name__[0]}-{config.power}-{config.seed}"
    run = wandb.init(
        project="Diff_QEP",
        name=config_dict['name'],
        id=os.getenv("SLURM_JOB_ID"),
        group=pde.__class__.__name__,
        config=config_dict
    )
    torch.manual_seed(config.seed)
    pde.sampled_pts(*config.N_train, sampled_type=config.sample_type)

    if config.likelihood.get("constraint_interval") is None:
        # For Eikonal PDE
        likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(
                num_tasks=config.output_dims,
                power=torch.tensor(config.power))
        likelihood.expected_log_prob =\
            lambda _, input: -pde.loss(input.mean, None, input.power)[0]
    else:
        # For Burger and Nonlinear-Elliptic PDE
        likelihood = gpytorch.likelihoods.QExponentialLikelihood(
            power=torch.tensor(config.power),
            noise_constraint=gpytorch.constraints.Interval(
                *config.likelihood["constraint_interval"])
        )
        likelihood.num_tasks = config.output_dims
    likelihood.noise = torch.tensor(config.likelihood.get("noise", 0.1))

    # model.pde is pde after initialization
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

        ls = model.covar_module.base_kernel.lengthscale.squeeze()
        run.log({
            'loss': loss.item(),
            'noise': model.likelihood.noise.item(),
            f'lengthscale_{pde.vars[0]}': ls[0].mean().item(), 
            f'lengthscale_{pde.vars[1]}': ls[1].mean().item(),
        })
        optimizer.step()

    model.eval()
    pde.sampled_pts(*config.N_test)

    with gpytorch.settings.fast_pred_var():
        m, v = model.predict(pde.X_db)

    u, v = pde.extract_solution(m, v)
    table = torch.cat([
        pde.X_db,
        torch.cat([u[0], u[1]]).unsqueeze(1),
        torch.cat([v[0], v[1]]).unsqueeze(1)
    ], dim=1)

    artifact = wandb.Artifact(
        name=f"{pde.__class__.__name__}-{config.power}",
        type="solution",
        metadata={
            **config_dict,
            'Nd': pde.X_domain.shape[0],
        },
        use_as="output",
        description=f"{config.seed}",
    )
    artifact.add(
        wandb.Table(
            columns=[*pde.vars, 'u', 'v'],
            data=table.numpy().tolist(),

        ),
        name=f"{config.seed}"
    )
    run.log_artifact(artifact)

    return table