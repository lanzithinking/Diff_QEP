"Solve nonlinear elliptic equation with Q-Exponential Process"

import os, argparse
import random
import numpy as np
import torch
from matplotlib import pyplot as plt
import timeit

# gpytorch imports
import sys
sys.path.insert(0,'../GPyTorch')
import gpytorch
from linear_operator.operators import DiagLinearOperator

from elliptic_IP import *
# from elliptic_QEP_NGD import solution
from elliptic_FEM import solution

def main(seed=2025):
    parser = argparse.ArgumentParser()
    parser.add_argument('--power', nargs='?', type=float, default=1.0)
    args = parser.parse_args()

    # Setting manual seed for reproducibility
    # seed=2025
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    
    # set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using the '+device+' device...')
    
    POWER = torch.tensor(args.power, device=device)
    
    # generate data
    gamma = 1e-3
    # truth = lambda x: torch.log(torch.sin(2*torch.pi*x).sum(-1).exp() + (-torch.sin(2*torch.pi*x).sum(-1)).exp()) # true inverse solution
    truth = lambda x: torch.logsumexp(torch.sin(2*torch.pi*x).sum(-1).unsqueeze(-1)*torch.tensor([1,-1]), -1) # true inverse solution
    bdy = lambda x: torch.zeros(x.shape[:-1], device=device)
    rhs = lambda x: torch.ones(x.shape[:-1], device=device)
    domain=np.array([[0, 1], [0, 1]])
    N_dom, N_bdy, N_obs = 400, 100, 100
    obs_cond = lambda x: (x-torch.tensor([.5,.5])).square().sum(-1)<=.4**2
    elliptic = Elliptic_Inverse(gamma, bdy, rhs, domain, solution)
    elliptic.sampled_pts(N_dom, N_bdy, N_obs, obs_cond)
    elliptic_X = torch.cat([elliptic.X_domain,elliptic.X_boundary]).type(torch.float).to(device)
    lims = torch.from_numpy(domain.T)
    
    # # plot truth
    true_inverse = truth(elliptic.X_domain)
    # N_pts = int(np.sqrt(elliptic.Nd+elliptic.Nb))-2
    # plt.figure(figsize=(6,5))
    # plt.tick_params(axis='both', which='major', labelsize=15)
    # elliptic.plot_solution(true_inverse.reshape((N_pts,)*2))
    # plt.title('True Inverse Solution', fontsize=20)
    # os.makedirs('./results', exist_ok=True)
    # plt.savefig(os.path.join('./results', 'true_inverse_elliptic.png'), bbox_inches='tight')
    
    # Define model
    class QEPsolver(gpytorch.models.ApproximateQEP):
        def __init__(self, pde, num_inducing=256):#, likelihood=None):
            self.power = POWER
            self.pde = pde
            input_dims = self.pde.dim
            output_dims = 1+input_dims*2
            
            # inducing_points = torch.randn(2, num_inducing, input_dims)
            # inducing_points = lims[0] + torch.rand(2, num_inducing, input_dims) * lims.diff(dim=0)
            inducing_points = elliptic_X[torch.randperm(elliptic_X.size(0))[:num_inducing]].unsqueeze(0).repeat(2,1,1)
            batch_shape = torch.Size([2, output_dims])
            variational_distribution = gpytorch.variational.NaturalVariationalDistribution(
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
            # self.mean_module = gpytorch.means.ConstantMeanGradGrad(batch_shape=torch.Size([2]))
            self.mean_module = gpytorch.means.LinearMeanGradGrad(input_dims, batch_shape=torch.Size([2]))
            # self.base_kernel = gpytorch.kernels.RBFKernelGradGrad(ard_num_dims=input_dims, interleaved=False)
            self.base_kernel = gpytorch.kernels.Matern52KernelGradGrad(ard_num_dims=input_dims, eps=1e-4, interleaved=False, batch_shape=torch.Size([2]))
            self.covar_module = gpytorch.kernels.ScaleKernel(self.base_kernel)
            # if POWER==2:
            #     self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(0.1, 1))
            self.covar_module.base_kernel.register_constraint("raw_lengthscale", gpytorch.constraints.Interval(1e-2, 1))
            # self.likelihood = likelihood
    
        def forward(self, x):
            mean_x = self.mean_module(x) # ... x N x (2D+1)
            mean_x[...,-self.pde.Nb:,1:] = 0
            mean_x[1,:,-self.pde.dim:] = 0
            mask_idx = torch.zeros_like(mean_x)
            mask_idx[...,-self.pde.Nb:,1:] = 1
            mask_idx[1,:,-self.pde.dim:] = 1
            if not self.base_kernel._interleaved: mask_idx = mask_idx.transpose(-1, -2)
            covar_x = self.covar_module(x, mask_idx1=mask_idx.reshape(*mask_idx.shape[:-2],-1).bool()) # ... x N(2D+1) x N(2D+1)
            return gpytorch.distributions.MultitaskMultivariateQExponential(mean_x, covar_x, power=POWER, interleaved=False)
            # return gpytorch.distributions.MultivariateQExponential(mean_x, covar_x, power=POWER)
        
        def predict(self, testX):
            with torch.no_grad():
                output = self(testX)
                if type(likelihood) is gpytorch.likelihoods.QExponentialLikelihood:
                    output = output.to_data_uncorrelated_dist()
                predictions = likelihood(output)
                pred_m = predictions.mean
                pred_v = predictions.variance
            return pred_m, pred_v
    
    # likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=1+elliptic.dim*2, power=POWER)  # Value + Derivative
    # likelihood.expected_log_prob = lambda target, input: -elliptic.loss(input.mean, None, input.power)[0]
    # likelihood.expected_log_prob = lambda target, input: -elliptic.loss(input.rsample(torch.Size([10])), None, input.power)[0]
    likelihood = gpytorch.likelihoods.QExponentialLikelihood(power=POWER, noise_constraint=gpytorch.constraints.Interval(1e-2,1.0))
    likelihood._shaped_noise_covar = lambda _: DiagLinearOperator(torch.cat([likelihood.noise*torch.ones(elliptic.Nd+elliptic.Nb, device=likelihood.noise.device),
                                                                             elliptic.gamma**2*torch.ones(elliptic.No, device=likelihood.noise.device)]))
    likelihood.noise = torch.tensor(.02)
    model = QEPsolver(pde=elliptic)#, likelihood=likelihood)
    # model.covar_module.base_kernel.lengthscale = torch.tensor([.2, .2])
    model.covar_module.base_kernel.lengthscale = torch.tensor([[.2, .2],[.25, .25]]).unsqueeze(1)
    
    # set device
    model = model.to(device)
    likelihood = likelihood.to(device)
    
    # "Loss" for QEPs - the marginal log likelihood
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=model.pde.Nd+model.pde.Nb+model.pde.No)
    
    # Use the adam optimizer
    variational_ngd_optimizer = gpytorch.optim.NGD(model.variational_parameters(), num_data=model.pde.Nd+model.pde.Nb+model.pde.No, lr=0.01)
    hyperparameter_optimizer = torch.optim.Adam([
        {'params': model.hyperparameters()},
        {'params': likelihood.parameters()},
    ], lr=0.005)  # Includes QExponentialLikelihood parameters
    # lr = 0.1
    # optimizer = torch.optim.Adam([
    #     {'params': model.hyperparameters(), 'lr': lr * 0.1},
    #     {'params': model.variational_parameters()},
    #     # {'params': likelihood.parameters()},
    # ])#, lr=lr, momentum=0.9, nesterov=True, weight_decay=0)
    
    # training
    training_iter = 2000
    
    # Find optimal model hyperparameters
    model.train()
    likelihood.train()
    
    loss_list = []
    RLE1_list = []
    RLE2_list = []
    RLEi_list = []
    time_ = timeit.default_timer()
    for i in range(training_iter):
        variational_ngd_optimizer.zero_grad()
        hyperparameter_optimizer.zero_grad()
        with gpytorch.settings.cholesky_jitter(double_value=1e-4):
            output = model(elliptic_X)
            # loss = -mll(output, None).sum() #- output.log_prob(torch.zeros_like(output.mean))/elliptic_X.shape[0]
            # if i==0:
            u0 = output.mean.detach().clone()
            linrz = None
            new_mean, new_cov = model.pde.propagate_distribution(output.mean, output._covar, u0, linrz, model.base_kernel._interleaved)
            # new_var = new_cov.diagonal(); new_var[-model.pde.No:] = model.pde.gamma**2
            # new_cov = DiagLinearOperator(new_var)
            loss = -mll(gpytorch.distributions.MultivariateQExponential(new_mean, new_cov, power=output.power), 
                        torch.cat([model.pde.rhs_f, model.pde.bdy_g, model.pde.obs_v.to(device)],-1)).sum() #- output.log_prob(torch.zeros_like(output.mean)).sum()#/elliptic_X.shape[0]
        loss.backward()
        variational_ngd_optimizer.step()
        hyperparameter_optimizer.step()
        # u0 = output.mean.detach().clone()
        # linrz = model.pde.linearization(u0)
        loss_list.append(loss.item())
        diff = true_inverse - elliptic.extract_solution(u0)[0][-2].detach().cpu()
        RLE1_list.append((diff.abs().sum()/true_inverse.abs().sum()).item())
        RLE2_list.append((diff.square().sum().sqrt()/true_inverse.square().sum().sqrt()).item())
        RLEi_list.append((diff.abs().max()/true_inverse.abs().max()).item())
        if i==0:
            min_loss = loss_list[-1]
            optim_model = model.state_dict()
            optim_likelihood = likelihood.state_dict()
        else:
            if loss_list[-1] < min_loss:
                min_loss = loss_list[-1]
                optim_model = model.state_dict()
                optim_likelihood = likelihood.state_dict()
        print("Iter %d/%d - Loss: %.3f   lengthscales: %.3f, %.3f   noise: %.3f" % (
            i + 1, training_iter, loss.item(),
            model.covar_module.base_kernel.lengthscale.squeeze()[0].mean(),
            model.covar_module.base_kernel.lengthscale.squeeze()[1].mean(),
            likelihood.noise.item()
        ))
    time_ = timeit.default_timer()-time_
    print('Time used: {}'.format(time_))
    
    # save model
    os.makedirs('./results', exist_ok=True)
    torch.save({'model': optim_model, 'likelihood': optim_likelihood}, os.path.join('./results','inverse_elliptic_QEP_q'+str(round(POWER.cpu().item(),1))+'_seed'+str(seed)+'_NGD.dat'))
    
    # Set into eval mode
    model.load_state_dict(optim_model)
    likelihood.load_state_dict(optim_likelihood)
    model.eval()
    likelihood.eval()
    
    # # Test points
    # N_dom, N_bdy, N_obs = 900, 100, N_obs
    # elliptic.sampled_pts(N_dom, N_bdy, N_obs)
    # elliptic_X = torch.cat([elliptic.X_domain,elliptic.X_boundary]).type(torch.float).to(device)
    #
    # # Make predictions
    # with gpytorch.settings.fast_pred_var():
    #     pred_m, pred_v = model.predict(elliptic_X)
    output = model(elliptic_X)
    pred_m, pred_v = output.mean, output.variance
    
    # plot
    fig, axes = plt.subplots(1,3, figsize=(20,5))
    N_pts = int(np.sqrt(elliptic.Nd+elliptic.Nb))-2
    
    # import os
    # os.makedirs('./results', exist_ok=True)
    # import matplotlib.pyplot as plt
    # inducing points
    induc_pts = model.variational_strategy.inducing_points.detach().cpu()
    # PDE solution
    u = elliptic.extract_solution(pred_m)[0][0].detach().cpu()
    axes.flat[0].tick_params(axis='both', which='major', labelsize=15)
    elliptic.plot_solution(u.reshape((N_pts,)*2), ax=axes.flat[0])
    axes.flat[0].autoscale(False)
    axes.flat[0].scatter(induc_pts[0,:,0],induc_pts[0,:,1], marker='x')
    # axes.flat[0].set_xlim(domain[0]); axes.flat[0].set_ylim(domain[1])
    axes.flat[0].set_title('PDE Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=18)
    # inverse solution
    a = elliptic.extract_solution(pred_m)[0][-2].detach().cpu()
    axes.flat[1].tick_params(axis='both', which='major', labelsize=15)
    elliptic.plot_solution(a.reshape((N_pts,)*2), ax=axes.flat[1])
    axes.flat[1].autoscale(False)
    axes.flat[1].scatter(induc_pts[1,:,0],induc_pts[1,:,1], marker='x')
    axes.flat[1].set_title('Inverse Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=18)
    # uncertainty
    w = elliptic.extract_solution(pred_v)[0][-2].detach().cpu()
    axes.flat[2].tick_params(axis='both', which='major', labelsize=15)
    elliptic.plot_solution(w.reshape((N_pts,)*2), ax=axes.flat[2])
    axes.flat[2].scatter(model.pde.obs_p[:,0],model.pde.obs_p[:,1], marker='o', color='r')
    axes.flat[2].set_title('Uncertainty of Inverse Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=14)
    # save
    plt.savefig(os.path.join('./results', 'inverse_elliptic_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.png'), bbox_inches='tight')
    
    # summarize errors
    print('Relative error in L1 norm: {}'.format(RLE1_list[-1]))
    print('Relative error in L2 norm: {}'.format(RLE2_list[-1]))
    print('Relative error in Linf norm: {}'.format(RLEi_list[-1]))
    
    # # save to file
    # data = np.array([RLE1_list, RLE2_list, RLEi_list])
    # np.save(os.path.join('./results','inverse_elliptic_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.npy'), data)
    # stats = np.array([RLE1_list[-1], RLE2_list[-1], RLEi_list[-1], time_])
    # stats = np.array([seed,'q='+str(round(POWER.cpu().item(),1))]+[np.array2string(r, precision=4) for r in stats])[None,:]
    # header = ['seed', 'Method', 'RLE1', 'RLE2', 'RLEinf', 'time']
    # f_name = os.path.join('./results','inverse_elliptic_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.txt')
    # with open(f_name,'ab') as f:
    #     np.savetxt(f,stats,fmt="%s",delimiter=',',header=','.join(header) if seed==2025 else '')
    
if __name__ == '__main__':
    main()
    # n_seed = 10; i=0; n_success=0; n_failure=0
    # while n_success < n_seed and n_failure < 10* n_seed:
    #     seed_i=2025+i*10
    #     try:
    #         print("Running for seed %d ...\n"% (seed_i))
    #         main(seed=seed_i)
    #         n_success+=1
    #     except Exception as e:
    #         print(e)
    #         n_failure+=1
    #         pass
    #     i+=1