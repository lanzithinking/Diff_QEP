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

# Setting manual seed for reproducibility
seed=2025
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

POWER = torch.tensor(1.0)

# generate data
def franke(X, Y):
    term1 = .75*torch.exp(-((9*X - 2).pow(2) + (9*Y - 2).pow(2))/4)
    term2 = .75*torch.exp(-((9*X + 1).pow(2))/49 - (9*Y + 1)/10)
    term3 = .5*torch.exp(-((9*X - 7).pow(2) + (9*Y - 3).pow(2))/4)
    term4 = .2*torch.exp(-(9*X - 4).pow(2) - (9*Y - 7).pow(2))

    f = term1 + term2 + term3 - term4
    dfx = -2*(9*X - 2)*9/4 * term1 - 2*(9*X + 1)*9/49 * term2 + \
          -2*(9*X - 7)*9/4 * term3 + 2*(9*X - 4)*9 * term4
    dfy = -2*(9*Y - 2)*9/4 * term1 - 9/10 * term2 + \
          -2*(9*Y - 3)*9/4 * term3 + 2*(9*Y - 7)*9 * term4
    d2fx = ((2*(9*X - 2)*9/4)**2 - 2*9*9/4) * term1 + ((2*(9*X + 1)*9/49)**2 - 2*9*9/49) * term2 + \
          +((2*(9*X - 7)*9/4)**2 - 2*9*9/4) * term3 - ((2*(9*X - 4)*9)**2 - 2*9*9) * term4
    d2fy = ((2*(9*Y - 2)*9/4)**2 - 2*9*9/4) * term1 + (9/10)**2 * term2 + \
          +((2*(9*Y - 3)*9/4)**2 - 2*9*9/4) * term3 - ((2*(9*Y - 7)*9)**2 - 2*9*9) * term4

    return f, dfx, dfy, d2fx, d2fy

xv, yv = torch.meshgrid(torch.linspace(0, 1, 15), torch.linspace(0, 1, 15), indexing="ij")
train_x = torch.cat((
    xv.contiguous().view(xv.numel(), 1),
    yv.contiguous().view(yv.numel(), 1)),
    dim=1
)

f, dfx, dfy, d2fx, d2fy = franke(train_x[:, 0], train_x[:, 1])
train_y = torch.stack([f, dfx, dfy, d2fx, d2fy], -1).squeeze(1)

train_y += 0.05 * torch.randn(train_y.size()) # Add noise to both values and gradients
lb, ub = 0, 1.0

# Define model
class QEPModelWithDerivatives(gpytorch.models.ApproximateQEP):
    def __init__(self, input_dims, output_dims, num_inducing=128, likelihood=None):
        self.power = POWER
        # inducing_points = torch.randn(num_inducing, input_dims)
        inducing_points = lb + torch.rand(output_dims,num_inducing, input_dims) * (ub-lb)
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
        self.base_kernel = gpytorch.kernels.Matern52KernelGradGrad(ard_num_dims=input_dims, eps=1e-4, interleaved=False)
        self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
        # if POWER==2:
        #     self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0.3, 1))
        self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(1e-2, 2))
        self.likelihood = likelihood

    def forward(self, x):
        mean_x = self.mean_module(x) # ... x N x (D+1)
        covar_x = self.covar_module(x) # ... x N(D+1) x N(D+1)
        return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER, interleaved=False)
        # return gpytorch.distributions.MultivariateQExponential(mean_x, covar_x, power=POWER)

likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=train_y.size(-1), power=POWER, noise_constraint=gpytorch.constraints.Interval(1e-2,2))  # Value + Derivative
model = QEPModelWithDerivatives(train_x.size(-1), train_y.size(-1), likelihood=likelihood)

# training
training_iter = 1000


# Find optimal model hyperparameters
model.train()
likelihood.train()

# Use the adam optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)  # Includes QExponentialLikelihood parameters

# "Loss" for QEPs - the marginal log likelihood
mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_y.size(0))

for i in range(training_iter):
    optimizer.zero_grad()
    with gpytorch.settings.cholesky_jitter(double_value=1e-6):#gpytorch.settings.cholesky_max_tries(5):
        output = model(train_x)
        loss = -mll(output, train_y).sum()
    loss.backward()
    print("Iter %d/%d - Loss: %.3f   lengthscales: %.3f, %.3f   noise: %.3f" % (
        i + 1, training_iter, loss.item(),
        model.covar_module.base_kernel.lengthscale.squeeze()[0],
        model.covar_module.base_kernel.lengthscale.squeeze()[1],
        model.likelihood.noise.item()
    ))
    optimizer.step()

# Set into eval mode
model.eval()
likelihood.eval()

# Initialize plots
fig, ax = plt.subplots(2, train_y.size(-1), figsize=(20, 10))

# Test points
n1, n2 = 50, 50
xv, yv = torch.meshgrid(torch.linspace(0, 1, n1), torch.linspace(0, 1, n2), indexing="ij")
f, dfx, dfy, d2fx, d2fy = franke(xv, yv)

# Make predictions
with torch.no_grad(), gpytorch.settings.fast_computations(log_prob=False, covar_root_decomposition=False):
    test_x = torch.stack([xv.reshape(n1*n2, 1), yv.reshape(n1*n2, 1)], -1).squeeze(1)
    predictions = likelihood(model(test_x))
    mean = predictions.mean
    if mean.ndim == 3: mean = mean.mean(0)

extent = (xv.min(), xv.max(), yv.max(), yv.min())
ax[0, 0].imshow(f, extent=extent, cmap=cm.jet)
ax[0, 0].set_title('True values')
ax[0, 1].imshow(dfx, extent=extent, cmap=cm.jet)
ax[0, 1].set_title('True x-derivatives')
ax[0, 2].imshow(dfy, extent=extent, cmap=cm.jet)
ax[0, 2].set_title('True y-derivatives')
ax[0, 3].imshow(d2fx, extent=extent, cmap=cm.jet)
ax[0, 3].set_title('True 2nd-order x-derivatives')
ax[0, 4].imshow(d2fy, extent=extent, cmap=cm.jet)
ax[0, 4].set_title('True 2nd-order y-derivatives')

ax[1, 0].imshow(mean[:, 0].detach().numpy().reshape(n1, n2), extent=extent, cmap=cm.jet)
ax[1, 0].set_title('Predicted values')
ax[1, 1].imshow(mean[:, 1].detach().numpy().reshape(n1, n2), extent=extent, cmap=cm.jet)
ax[1, 1].set_title('Predicted x-derivatives')
ax[1, 2].imshow(mean[:, 2].detach().numpy().reshape(n1, n2), extent=extent, cmap=cm.jet)
ax[1, 2].set_title('Predicted y-derivatives')
ax[1, 3].imshow(mean[:, 3].detach().numpy().reshape(n1, n2), extent=extent, cmap=cm.jet)
ax[1, 3].set_title('Predicted 2nd-order x-derivatives')
ax[1, 4].imshow(mean[:, 4].detach().numpy().reshape(n1, n2), extent=extent, cmap=cm.jet)
ax[1, 4].set_title('Predicted 2nd-order y-derivatives')
# save
plt.savefig('QEP_q'+str(POWER.item())+'_diff2d_2ders_variational.png', bbox_inches='tight')