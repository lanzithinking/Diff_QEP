"Showcase Q-Exponential Process Regression with Derivative Information"

import random
import numpy as np
import torch
from matplotlib import pyplot as plt

# gpytorch imports
import sys
sys.path.insert(0,'../GPyTorch')
import gpytorch

# Setting manual seed for reproducibility
seed=2025
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

POWER = torch.tensor(2.0)

# generate data
lb, ub = 1.0, 2.0
n = 100

f = {'fun': lambda ts: torch.tensor([(-1.0/2*t**2+1.0/3*t)*(t>=0 and t<=1.0/3) + 
                                     (1.0/2*t**2-1.0/3*t+1.0/9)*(t>1.0/3 and t<=2.0/3) + 
                                     (-1.0/2*t**2+t-1.0/3)*(t>2.0/3 and t<=1) for t in ts]),
     'diff': lambda ts: torch.tensor([(-t+1.0/3)*(t>=0 and t<=1.0/3) + 
                                      (t-1.0/3)*(t>1.0/3 and t<=2.0/3) + 
                                      (-t+1.0)*(t>2.0/3 and t<=1) for t in ts]),
     'diff2': lambda ts: torch.tensor([(-1.0)*(t>=0 and t<=1.0/3) + 
                                       (1.0)*(t>1.0/3 and t<=2.0/3) + 
                                       (-1.0)*(t>2.0/3 and t<=1) for t in ts])}

train_x = torch.linspace(lb, ub, n).unsqueeze(-1)
train_y = torch.stack([
    f['fun']((train_x-lb)/(ub-lb)),
    1.0/(ub-lb)*f['diff']((train_x-lb)/(ub-lb)),
    (1.0/(ub-lb))**2*f['diff2']((train_x-lb)/(ub-lb))
], -1).squeeze(1)

train_y += 0.01 * torch.randn_like(train_y)


# Define model
class QEPModelWithDerivatives(gpytorch.models.ApproximateQEP):
    def __init__(self, input_dims, output_dims, num_inducing=64, likelihood=None):
        self.power = POWER
        # inducing_points = torch.randn(num_inducing, input_dims)
        inducing_points = lb + torch.rand(num_inducing, input_dims) * (ub-lb)
        # inducing_points = train_x[torch.randperm(train_x.size(0))[:num_inducing]]
        batch_shape = torch.Size([output_dims])
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
        # variational_distribution = gpytorch.variational.MeanFieldVariationalDistribution(
            num_inducing_points=num_inducing,
            batch_shape=batch_shape,
            power=self.power
        )
        # variational_strategy = #gpytorch.variational.LMCVariationalStrategy(
        # variational_strategy = gpytorch.variational.VariationalStrategy(
        variational_strategy = gpytorch.variational.MultitaskVariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
            # jitter_val = 1.0e-4
        )#,
        #     num_tasks=output_dims,
        #     num_latents=output_dims,
        #     latent_dim=-1,
        # )
        
        super().__init__(variational_strategy)
        # self.mean_module = gpytorch.means.ConstantMeanGradGrad()
        self.mean_module = gpytorch.means.LinearMeanGradGrad(input_dims)
        # self.base_kernel = gpytorch.kernels.RBFKernelGradGrad(ard_num_dims=input_dims)
        self.base_kernel = gpytorch.kernels.Matern52KernelGradGrad(ard_num_dims=input_dims, eps=1e-4)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
        # if POWER==2:
        #     self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0.3, 1))
        self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(1e-2, 2))
        self.likelihood = likelihood

    def forward(self, x):
        mean_x = self.mean_module(x) # ... x N x (D+1)
        covar_x = self.covar_module(x) # ... x N(D+1) x N(D+1)
        return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER)
        # return gpytorch.distributions.MultivariateQExponential(mean_x, covar_x, power=POWER)

likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=train_y.size(-1), power=POWER, noise_constraint=gpytorch.constraints.Interval(1e-2,2))  # Value + Derivative
model = QEPModelWithDerivatives(train_x.size(-1), train_y.size(-1), likelihood=likelihood)

# training
training_iter = 1000


# Find optimal model hyperparameters
model.train()
likelihood.train()

# Use the adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  # Includes QExponentialLikelihood parameters

# "Loss" for QEPs - the marginal log likelihood
mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_y.size(0))

for i in range(training_iter):
    optimizer.zero_grad()
    output = model(train_x)
    loss = -mll(output, train_y).sum()
    loss.backward()
    print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
        i + 1, training_iter, loss.item(),
        model.covar_module.base_kernel.lengthscale.item(),
        model.likelihood.noise.item()
    ))
    optimizer.step()

# Set into eval mode
model.eval()
likelihood.eval()

# Make predictions
with torch.no_grad(), gpytorch.settings.max_cg_iterations(50):
    test_x = torch.linspace(lb, ub, 51).unsqueeze(-1)
    predictions = likelihood(model(test_x))
    mean = predictions.mean
    lower, upper = predictions.confidence_region()

# Initialize plots
f, axs = plt.subplots(1, 3, figsize=(15, 6))

for i, ax in enumerate(axs):
    # Plot training data as black stars
    ax.plot(train_x.squeeze(-1).detach().numpy(), train_y[:, i].detach().numpy(), 'k*')
    # Predictive mean as blue line
    ax.plot(test_x.squeeze(-1).numpy(), mean[:, i].numpy(), 'b')
    # Shade in confidence
    ax.fill_between(test_x.squeeze(-1).numpy(), lower[:, i].numpy(), upper[:, i].numpy(), alpha=0.5)
    ax.legend(['Observed Values', 'Mean', 'Confidence'])
    ax.set_title({0:'Function values',1:'1st-order Derivatives',2:'2nd-order Derivatives'}[i])

# save
plt.savefig('QEP_q'+str(POWER.item())+'_diff1d_variational.png', bbox_inches='tight')