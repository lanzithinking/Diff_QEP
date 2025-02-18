"Showcase Q-Exponential Process Regression with Derivative Information"

import random
import numpy as np
import torch
from matplotlib import cm
from matplotlib import pyplot as plt

# gpytorch imports
import sys
sys.path.insert(0,'../GPyTorch')
import gpytorch

from diff_func import *

# Setting manual seed for reproducibility
seed=2025
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

POWER = torch.tensor(2.0)

# generate data
data_id = 0
fun_names = ['rosenbrock', 'himmelblau', 'rastrigin', 'holdertable', 'schaffer']
dom_limit = {'rosenbrock':[[-2,2],[-1,3]],
             'himmelblau':[[-5,5],[-5,5]],
             'rastrigin':[[-5,5],[-5,5]],
             'holdertable':[[-10,10],[-10,10]],
             'schaffer':[[-50,50],[-50,50]]
             }
f_name = fun_names[data_id]
fun = eval(f_name)
grad = eval(f_name+'_grad')
xlim, ylim = dom_limit[f_name]
lims = torch.tensor(dom_limit[f_name]).t()

nx, ny = 20, 20
xv, yv = torch.meshgrid(torch.linspace(xlim[0], xlim[1], nx), torch.linspace(ylim[0], ylim[1], ny), indexing="xy")
train_x = torch.cat((
    xv.contiguous().view(xv.numel(), 1),
    yv.contiguous().view(yv.numel(), 1)),
    dim=1
)

f = fun(train_x.T)
df = grad(train_x.T)
train_y = torch.cat([f, df]).T.squeeze(1)

train_y += 0.05 * torch.randn(train_y.size()) # Add noise to both values and gradients


# Define model
class QEPModelWithDerivatives(gpytorch.models.ApproximateQEP):
    def __init__(self, input_dims, output_dims, num_inducing=64, likelihood=None):
        self.power = POWER
        # inducing_points = torch.randn(num_inducing, input_dims)
        inducing_points = lims[0] + torch.rand(num_inducing, input_dims) * lims.diff(dim=0)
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
        self.mean_module = gpytorch.means.ConstantMeanGrad()
        # self.mean_module = gpytorch.means.LinearMeanGrad(input_dims)
        # self.base_kernel = gpytorch.kernels.RBFKernelGrad(ard_num_dims=input_dims)
        self.base_kernel = gpytorch.kernels.Matern52KernelGrad(nu=1.5, ard_num_dims=input_dims)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
        if data_id ==0 and POWER==2:
            self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0.3, 1))
        if data_id >=2:
            self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0, 1))
        self.likelihood = likelihood

    def forward(self, x):
        mean_x = self.mean_module(x) # ... x N x (D+1)
        # batch_shape = mean_x.shape[:-2]
        # mean_x = mean_x.view(*batch_shape, -1)
        covar_x = self.covar_module(x) # ... x N(D+1) x N(D+1)
        return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER)
        # return gpytorch.distributions.MultivariateQExponential(mean_x, covar_x, power=POWER)

likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=train_y.size(-1), power=POWER)  # Value + Derivative
model = QEPModelWithDerivatives(train_x.size(-1), train_y.size(-1), likelihood=likelihood)
# model.covar_module.base_kernel.lengthscale = torch.ones_like(model.covar_module.base_kernel.lengthscale)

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
    print("Iter %d/%d - Loss: %.3f   lengthscales: %.3f, %.3f   noise: %.3f" % (
        i + 1, training_iter, loss.item(),
        model.covar_module.base_kernel.lengthscale.squeeze()[0].mean(),
        model.covar_module.base_kernel.lengthscale.squeeze()[1].mean(),
        model.likelihood.noise.item()
    ))
    optimizer.step()

# Set into eval mode
model.eval()
likelihood.eval()

# Test points
n1, n2 = 50, 50
xv, yv = torch.meshgrid(torch.linspace(xlim[0], xlim[1], n1), torch.linspace(ylim[0], ylim[1], n2), indexing="xy")
f = fun([xv, yv])
dfx, dfy = grad([xv, yv]).split([n1, n2])

# Make predictions
with torch.no_grad(), gpytorch.settings.fast_computations(log_prob=False, covar_root_decomposition=False):
    test_x = torch.stack([xv.reshape(n1*n2, 1), yv.reshape(n1*n2, 1)], -1).squeeze(1)
    predictions = likelihood(model(test_x))
    mean = predictions.mean
    if mean.ndim == 3: mean = mean.mean(0)

# Initialize plots
fig, ax = plt.subplots(2, 3, figsize=(15, 10))

# extent = (xv.min(), xv.max(), yv.max(), yv.min())
extent = xlim+ylim
ax[0, 0].imshow(f, origin='lower', extent=extent, cmap=cm.jet)
ax[0, 0].set_title('True values')
ax[0, 1].imshow(dfx, origin='lower', extent=extent, cmap=cm.jet)
ax[0, 1].set_title('True x-derivatives')
ax[0, 2].imshow(dfy, origin='lower', extent=extent, cmap=cm.jet)
ax[0, 2].set_title('True y-derivatives')

ax[1, 0].imshow(mean[:, 0].detach().numpy().reshape(n1, n2), origin='lower', extent=extent, cmap=cm.jet)
ax[1, 0].set_title('Predicted values')
ax[1, 1].imshow(mean[:, 1].detach().numpy().reshape(n1, n2), origin='lower', extent=extent, cmap=cm.jet)
ax[1, 1].set_title('Predicted x-derivatives')
ax[1, 2].imshow(mean[:, 2].detach().numpy().reshape(n1, n2), origin='lower', extent=extent, cmap=cm.jet)
ax[1, 2].set_title('Predicted y-derivatives')
# save
plt.savefig('QEP_q'+str(POWER.item())+'_diff2d_'+f_name+'_variational.png', bbox_inches='tight')