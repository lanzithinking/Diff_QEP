"Solve PDE with Q-Exponential Process"

import sys, torch
import wandb.wandb_run
from PDEbase import PDE

torch.set_default_dtype(torch.float64)

sys.path.insert(0, 'GPyTorch')
import gpytorch
from linear_operator.operators import DiagLinearOperator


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
        self.covar_module.base_kernel.register_constraint("raw_lengthscale",
                            gpytorch.constraints.Interval(1e-2, 1))
        
    def forward(self, x):
        n = x.shape[-2]
        mean_x = self.mean_module(x)[..., :-1]
        covar_x = self.covar_module(x)[..., :-n, :-n]
        return gpytorch.distributions.MultitaskMultivariateQExponential(
            mean_x, covar_x, power=self.power, interleaved=False)

    def predict(self, x, likelihood):
        # raise DeprecationWarning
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

import wandb

def solve(pde:PDE, run:wandb.wandb_run.Run)->torch.Tensor:
    run.define_metric('loss', summary='min')
    run.define_metric('RL2', summary='min')
    run.define_metric('MAE', summary='min')
    run.define_metric('MSE', summary='min')
    run.define_metric('MAX', summary='min')
    torch.manual_seed(run.config.seed)

    pde.sampled_pts(*run.config.N_train)

    likelihood = gpytorch.likelihoods.QExponentialLikelihood(
        power=torch.tensor(run.config.power),
        noise_constraint=gpytorch.constraints.Interval(1e-2, 1))
    likelihood.noise = torch.tensor(run.config.noise)
    model = QEPsolver(run.config.power, pde, run.config.num_inducing)
    model.covar_module.base_kernel.lengthscale = torch.tensor(run.config.lengthscale)

    run.summary['params'] = torch.nn.utils.parameters_to_vector(model.parameters()).numel()

    model.train()
    likelihood.train()

    variational_ngd_opt = gpytorch.optim.NGD(model.variational_parameters(),
                                num_data=model.pde.X_db.shape[0], lr=run.config.vngd_lr)
    hyperparameter_opt = torch.optim.Adam([
        {'params': model.hyperparameters()},
        {'params': likelihood.parameters()},
    ], lr=run.config.hyper_lr)

    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=model.pde.X_db.shape[0])

    truth = torch.tensor(run.config.truth)

    for _ in range(run.config.train_iter):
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
                        torch.cat([model.pde.rhs, model.pde.bdy], -1)).sum()
        solution = pde.extract_solution(output.mean, None)[0][0].detach()
        diff = (solution - truth).reshape(run.config.shape)
        run.log({
            'loss': loss.item(),
            'noise': likelihood.noise.item(),
            'lengthscale': (
                model.covar_module.base_kernel.lengthscale.squeeze()[0].mean(),
                model.covar_module.base_kernel.lengthscale.squeeze()[1].mean()),
            'solution': wandb.Image(solution.reshape(run.config.shape).unsqueeze(-1).numpy()),
            'error': wandb.Image(diff.reshape(run.config.shape).unsqueeze(-1).numpy()),
            'RL2': (diff.square().sum() / truth.square().sum()).sqrt(),
            'MAE': diff.abs().mean(),
            'MSE': diff.square().mean(),
            'MAX': diff.abs().max(),
        }, step=_)
        loss.backward()
        variational_ngd_opt.step()
        hyperparameter_opt.step()
    
    model.eval()
    likelihood.eval()

    m, v = output.mean, output.variance
    
    return pde.extract_solution(m, v)[0][0].detach()
