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
seed=2024
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

POWER = torch.tensor(1.5)

# generate data
lb, ub = 0.0, 1.0
n = 50

f = {'fun': lambda ts: torch.tensor([1.5*t*(t>=0 and t<=1) + (3.5-2*t)*(t>1 and t<=1.5) + (3*t-4)*(t>1.5 and t<=2) for t in ts]),
     'diff': lambda ts: torch.tensor([1.5*(t>=0 and t<=1) - 2*(t>1 and t<=1.5) + 3*(t>1.5 and t<=2) for t in ts])}

train_x = torch.linspace(lb, ub, n).unsqueeze(-1)
train_y = torch.stack([
    f['fun'](train_x * 2),
    2*f['diff'](train_x * 2)
], -1).squeeze(1)

train_y += 0.1 * torch.randn(n, 2)


# Define model
class QEPModelWithDerivatives(gpytorch.models.ExactQEP):
    def __init__(self, train_x, train_y, likelihood):
        super(QEPModelWithDerivatives, self).__init__(train_x, train_y, likelihood)
        # self.mean_module = gpytorch.means.ConstantMeanGrad()
        self.mean_module = gpytorch.means.LinearMeanGrad(train_x.size(-1))
        # self.base_kernel = gpytorch.kernels.RBFKernelGrad()
        self.base_kernel = gpytorch.kernels.Matern52KernelGrad(nu=1.5)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER)

likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=2, power=POWER)  # Value + Derivative
model = QEPModelWithDerivatives(train_x, train_y, likelihood)

# training
training_iter = 1000


# Find optimal model hyperparameters
model.train()
likelihood.train()

# Use the adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  # Includes QExponentialLikelihood parameters

# "Loss" for QEPs - the marginal log likelihood
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

for i in range(training_iter):
    optimizer.zero_grad()
    output = model(train_x)
    loss = -mll(output, train_y)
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

# Initialize plots
f, (y1_ax, y2_ax) = plt.subplots(1, 2, figsize=(12, 6))

# Make predictions
with torch.no_grad(), gpytorch.settings.max_cg_iterations(50):
    test_x = torch.linspace(lb, ub, 500)
    predictions = likelihood(model(test_x))
    mean = predictions.mean
    lower, upper = predictions.confidence_region()

# Plot training data as black stars
y1_ax.plot(train_x.detach().numpy(), train_y[:, 0].detach().numpy(), 'k*')
# Predictive mean as blue line
y1_ax.plot(test_x.numpy(), mean[:, 0].numpy(), 'b')
# Shade in confidence
y1_ax.fill_between(test_x.numpy(), lower[:, 0].numpy(), upper[:, 0].numpy(), alpha=0.5)
y1_ax.legend(['Observed Values', 'Mean', 'Confidence'])
y1_ax.set_title('Function values')

# Plot training data as black stars
y2_ax.plot(train_x.detach().numpy(), train_y[:, 1].detach().numpy(), 'k*')
# Predictive mean as blue line
y2_ax.plot(test_x.numpy(), mean[:, 1].numpy(), 'b')
# Shade in confidence
y2_ax.fill_between(test_x.numpy(), lower[:, 1].numpy(), upper[:, 1].numpy(), alpha=0.5)
y2_ax.legend(['Observed Derivatives', 'Mean', 'Confidence'])
y2_ax.set_title('Derivatives')
# save
plt.savefig('QEP_q'+str(POWER.item())+'_diff1d.png', bbox_inches='tight')