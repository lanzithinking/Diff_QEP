"Solve PDE with Q-Exponential Process"

import os, sys
import torch, pandas as pd
import plotly.graph_objects as go
import wandb.wandb_run

torch.set_default_dtype(torch.float64)

sys.path.insert(0, 'GPyTorch')
import gpytorch
from PDEbase import PDE

class QEPsolver(gpytorch.models.ApproximateQEP):
    likelihood: gpytorch.likelihoods.Likelihood

    def __init__(self, power:float, pde:PDE, num_inducing:int):
        self.power = torch.tensor(power)
        self.pde = pde

        inducing_points = self.pde.X_db[torch.randperm(self.pde.X_db.shape[0])[:num_inducing]]
        
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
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
            ard_num_dims=self.pde.domain.ndim, eps=1.0e-4, interleaved=False)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)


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



def solve(pde:PDE, run:wandb.wandb_run.Run)->torch.Tensor:
    os.makedirs(f'csv/{run.group}', exist_ok=True)
    os.makedirs(f'html/{run.group}', exist_ok=True)

    run.define_metric('loss', summary='min')
    run.define_metric('RL2', summary='min')
    run.define_metric('RL1', summary='min')
    run.define_metric('RLI', summary='min')
    torch.manual_seed(run.config.seed)

    pde.sampled_pts(*run.config.N_train)


    # model.pde is pde after initialization
    model = QEPsolver(run.config.power, pde, run.config.num_inducing)
    model.covar_module.base_kernel.register_constraint(
        "raw_lengthscale",
        gpytorch.constraints.Interval(*run.config.constraints_interval)
    )

    setattr(model, 'likelihood',  gpytorch.likelihoods.QExponentialLikelihood(
        power=torch.tensor(run.config.power),
        noise_constraint=gpytorch.constraints.Interval(*run.config.constraints_interval)
    ))

    model.likelihood.noise = torch.tensor(run.config.noise)

    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=run.config.lr)
    mll = gpytorch.mlls.VariationalELBO(model.likelihood, model,
                                num_data=model.pde.X_db.shape[0])
    
    truth = torch.tensor(run.config.truth)
    norms = [ truth.abs().max(), truth.abs().sum(), truth.square().sum() ]
    df = pd.DataFrame(index=range(run.config.train_iter),
        columns=[ 'power', 'seed', 'loss', 'noise', 'RL2', 'RL1', 'RLI' ])
    df['power'] = run.config.power
    df['seed'] = run.config.seed

    for step in range(run.config.train_iter):
        optimizer.zero_grad()

        with gpytorch.settings.cholesky_jitter(double_value=1e-6):
            output = model(model.pde.X_db)
            u0 = output.mean.detach().clone()
            linrz = None
            m, v = model.pde.propagate_distribution(output.mean, output._covar,
                u0, linrz, model.base_kernel._interleaved)
            loss = -mll(gpytorch.distributions.MultivariateQExponential(m, v, power=output.power),
                        torch.cat([model.pde.rhs, model.pde.bdy], dim=-1)).sum()
        solution = pde.extract_solution(output.mean, None)[0][0].detach()
        diff = (solution - truth).reshape(run.config.shape)
        df.loc[step, 'loss'] = loss.item()
        df.loc[step, 'noise'] = model.likelihood.noise.item()
        df.loc[step, 'RL2'] = (diff.square().sum() / norms[2]).sqrt().item()
        df.loc[step, 'RL1'] = (diff.abs().sum() / norms[1]).item()
        df.loc[step, 'RLI'] = (diff.abs().max() / norms[0]).item()
        df.iloc[:step+1].to_csv(f'csv/{run.group}/{run.id}.csv', index=True, index_label='step')
        run.log({
            'loss': loss.item(),
            'noise': model.likelihood.noise.item(),
            'lengthscale': (
                model.covar_module.base_kernel.lengthscale.squeeze()[0].mean(),
                model.covar_module.base_kernel.lengthscale.squeeze()[1].mean()),
            'solution': wandb.Image(solution.reshape(run.config.shape).unsqueeze(-1).numpy()),
            'error': wandb.Image(diff.unsqueeze(-1).numpy()),
            'RL2': df.loc[step, 'RL2'],
            'RL1': df.loc[step, 'RL1'],
            'RLI': df.loc[step, 'RLI'],
        }, step=step)
        if hasattr(run.config, 'save_freq') and step % run.config.save_freq == 0:
            go.Figure(data=[
                go.Surface(
                    x=pde.X_domain[:,0].reshape(run.config.shape),
                    y=pde.X_domain[:,1].reshape(run.config.shape),
                    z=solution.reshape(run.config.shape),
                    opacity=0.5, name='solution'),
                go.Scatter3d(
                    x=pde.X_domain[:,0],
                    y=pde.X_domain[:,1],
                    z=diff.flatten(),
                    mode='markers', name='diff'),
                ]).write_html(f'html/{run.group}/{run.id}.html',
                           include_plotlyjs='cdn', full_html=False,
                           div_id=f'{run.name}-{step}')
        loss.backward()
        optimizer.step()

    model.eval()
    pde.sampled_pts(*run.config.N_test)

    with gpytorch.settings.fast_pred_var():
        m, v = model.predict(pde.X_db)

    return pde.extract_solution(m, v)[0][0].detach()