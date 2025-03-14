"Solve nonlinear elliptic equation with Q-Exponential Process"

import os, argparse
import random
import numpy as np
import torch
from matplotlib import cm
from matplotlib import pyplot as plt

# gpytorch imports
import sys
sys.path.insert(0,'../GPyTorch')
import gpytorch
from linear_operator.operators import CatLinearOperator, DiagLinearOperator#, MaskedLinearOperator

from elliptic_PDE import *

def main(seed=2025):
    parser = argparse.ArgumentParser()
    parser.add_argument('power', nargs='?', type=float, default=2.0)
    args = parser.parse_args()

    # Setting manual seed for reproducibility
    # seed=2025
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using the '+device+' device...')
    
    POWER = torch.tensor(args.power, device=device)
    
    # generate data
    alpha = 1.0
    m = 3
    bdy = lambda x: (torch.sin(torch.pi*x).prod(-1) + 2 * torch.sin(4*torch.pi*x).prod(-1)).to(device)
    rhs = lambda x: ((torch.sin(torch.pi*x).prod(-1) + 2 * torch.sin(4*torch.pi*x).prod(-1) )**3 +\
                    2 * torch.pi**2 * (torch.sin(torch.pi*x).prod(-1) + 32 * torch.sin(4*torch.pi*x).prod(-1))).to(device)
    domain=np.array([[0, 1], [0, 1]])
    N_dom, N_bdy = 625, 100
    elliptic = Nonlinear_Elliptic(alpha, m, bdy, rhs, domain)
    elliptic.sampled_pts(N_dom, N_bdy)
    # elliptic._init_sol()
    elliptic_X = torch.cat([elliptic.X_domain,elliptic.X_boundary]).type(torch.float).to(device)
    lims = torch.from_numpy(domain.T)
    
    # Define model
    class QEPsolver(gpytorch.models.ApproximateQEP):
        def __init__(self, pde, num_inducing=256, likelihood=None):
            self.power = POWER
            self.pde = pde
            # self.ext_sol = torch.cat([self.pde.solution, self.pde.bdy_g, self.pde.solution.clone()])
            input_dims = self.pde.dim
            output_dims = 1+input_dims
            
            # inducing_points = torch.randn(num_inducing, input_dims)
            # inducing_points = lims[0] + torch.rand(num_inducing, input_dims) * lims.diff(dim=0)
            inducing_points = elliptic_X[torch.randperm(elliptic_X.size(0))[:num_inducing]]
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
            # self.base_kernel = gpytorch.kernels.RBFKernelGradGrad(ard_num_dims=input_dims, interleaved=False)
            self.base_kernel = gpytorch.kernels.Matern52KernelGradGrad(ard_num_dims=input_dims, eps=1e-4, interleaved=False)
            self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
            # if POWER==2:
            #     self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0.1, 1))
            self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(1e-2, 1))
            self.likelihood = likelihood
    
        def forward(self, x):
            N, D = x.shape[-2:]
            mean_x = self.mean_module(x) # ... x N x (2D+1)
            covar_x = self.covar_module(x) # ... x N(2D+1) x N(2D+1)
            # idx = torch.ones(mean_x.shape[-1], dtype=torch.bool); idx[1:(1+D)]=False
            # mean_x = mean_x[:,idx]
            mean_x = torch.cat([mean_x[:,:1],mean_x[:,(1+D):]],dim=1)
            # idx = torch.ones(covar_x.shape[-1], dtype=torch.bool); idx[N:N*(1+D)]=False
            # covar_x = MaskedLinearOperator(covar_x.to(torch.float64),idx,idx).to(mean_x.dtype)
            covar_x = CatLinearOperator(covar_x[:N],covar_x[N*(1+D):], output_device=covar_x.device)
            covar_x = CatLinearOperator(covar_x[:,:N],covar_x[:,N*(1+D):],dim=1, output_device=covar_x.device)
            return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER, interleaved=False)
            # return gpytorch.distributions.MultivariateQExponential(mean_x, covar_x, power=POWER)
    
    # likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=elliptic.dim+1, power=POWER)  # Value + Derivative
    likelihood = gpytorch.likelihoods.QExponentialLikelihood(power=POWER, noise_constraint=gpytorch.constraints.Interval(1e-2,1.0))
    # likelihood.expected_log_prob = lambda target, input: -elliptic.loss(input.mean, input.variance, input.power)[0]
    # likelihood.expected_log_prob = lambda target, input: -elliptic.loss(input.rsample(torch.Size([10])), None, input.power)[0]
    model = QEPsolver(pde=elliptic, likelihood=likelihood)
    # model.covar_module.base_kernel.lengthscale = torch.ones_like(model.covar_module.base_kernel.lengthscale)
    # set device
    model = model.to(device)
    
    
    # training
    training_iter = 1000
    
    
    # Find optimal model hyperparameters
    model.train()
    # likelihood.train()
    
    # Use the adam optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # Includes QExponentialLikelihood parameters
    # lr = 0.1
    # optimizer = torch.optim.Adam([
    #     {'params': model.hyperparameters(), 'lr': lr * 0.1},
    #     {'params': model.variational_parameters()},
    #     # {'params': likelihood.parameters()},
    # ])#, lr=lr, momentum=0.9, nesterov=True, weight_decay=0)
    
    # "Loss" for QEPs - the marginal log likelihood
    mll = gpytorch.mlls.VariationalELBO(model.likelihood, model, num_data=model.pde.Nd+model.pde.Nb)
    
    for i in range(training_iter):
        optimizer.zero_grad()
        with gpytorch.settings.cholesky_jitter(double_value=1e-6):
            output = model(elliptic_X)
            # loss = -mll(output, None).sum() - output.log_prob(torch.zeros_like(output.mean))/elliptic_X.shape[0]
            loss = -mll(gpytorch.distributions.MultivariateQExponential(model.pde.lhs(output.mean), DiagLinearOperator(model.pde.lhs(output.variance.sqrt())**2), power=output.power), 
                        torch.cat([model.pde.rhs_f, model.pde.bdy_g],-1)).sum() #- output.log_prob(torch.zeros_like(output.mean))#/elliptic_X.shape[0]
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
    # likelihood.eval()
    
    # # Test points
    # N_dom, N_bdy = 500, 100
    # elliptic.sampled_pts(N_dom, N_bdy)
    # elliptic._init_sol()
    # elliptic_X = torch.cat([elliptic.X_domain,elliptic.X_boundary])
    #
    # # Make predictions
    # with torch.no_grad(), gpytorch.settings.fast_computations(log_prob=False, covar_root_decomposition=False):
    #     predictions = likelihood(model(elliptic_X))
    #     mean = predictions.mean
    #     if mean.ndim == 3: mean = mean.mean(0)
    
    # plot
    fig, axes = plt.subplots(1,2, figsize=(14,5))
    
    # import os
    os.makedirs('./results', exist_ok=True)
    # import matplotlib.pyplot as plt
    u = elliptic.extract_solution(output.mean)[0][0].detach().cpu()
    elliptic.plot_solution(u.reshape((int(np.sqrt(elliptic.Nd)),)*2), ax=axes.flat[0])
    induc_pts = model.variational_strategy.inducing_points.detach().cpu()
    axes.flat[0].scatter(induc_pts[:,0],induc_pts[:,1], marker='x')
    axes.flat[0].set_xlim(domain[0]); axes.flat[0].set_ylim(domain[1])
    axes.flat[0].set_title('Solution')
    
    e = elliptic.loss(output.mean, power=output.power)[1].detach().cpu()
    if e.ndim>1: e = e.mean(0)
    elliptic.plot_solution(e.reshape((int(np.sqrt(elliptic.Nd)),)*2), ax=axes.flat[1])
    axes.flat[1].set_title('Residual')
    plt.savefig('./results/elliptic_QEP_q'+str(POWER.cpu().item())+'.png', bbox_inches='tight')
    
if __name__ == '__main__':
    main()
    # n_seed = 10; i=0; n_success=0; n_failure=0
    # while n_success < n_seed and n_failure < 10* n_seed:
    #     seed_i=2024+i*10
    #     try:
    #         print("Running for seed %d ...\n"% (seed_i))
    #         main(seed=seed_i)
    #         n_success+=1
    #     except Exception as e:
    #         print(e)
    #         n_failure+=1
    #         pass
    #     i+=1