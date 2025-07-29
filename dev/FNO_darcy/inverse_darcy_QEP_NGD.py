"Solve inverse Darcy problem with Q-Exponential Process"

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

from darcy_IP import *
from darcy_FEM import *
from read_data import *

def main():#seed=2025):
    parser = argparse.ArgumentParser()
    parser.add_argument('--power', nargs='?', type=float, default=2.0)
    parser.add_argument('--seed', nargs='?', type=int, default=2025)
    args = parser.parse_args()

    # Setting manual seed for reproducibility
    seed=args.seed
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
    
    n_obs = 2000
    folder = './results/obs'+str(n_obs)
    os.makedirs(folder, exist_ok=True)
    # generate data
    gamma = 1e-3
    # read data
    coeff, solution = read_data()
    # convert to function
    truth = interp_f(coeff) # true inverse solution
    bdy = lambda x: torch.zeros(x.shape[:-1], device=device)
    rhs = lambda x: torch.ones(x.shape[:-1], device=device)
    domain=np.array([[0, 1], [0, 1]])
    N_dom, N_bdy, N_obs = 2500, 1000, n_obs#100
    obs_cond = lambda x: (x-torch.tensor([.5,.5])).square().sum(-1)<=.4**2
    mesh_size = np.array([200, 200])
    solution = lambda x: solve_Darcy(x, mesh_size=mesh_size, plot=True, folder=folder)
    darcy = Inverse_Darcy(gamma, bdy, rhs, domain, solution)
    darcy.sampled_pts(N_dom, N_bdy, N_obs)#, obs_cond)
    darcy_X = torch.cat([darcy.X_domain,darcy.X_boundary]).type(torch.float).to(device)
    lims = torch.from_numpy(domain.T)
    
    # # plot truth
    true_inverse = truth(darcy.X_domain)
    N_pts = int(np.sqrt(darcy.Nd+darcy.Nb))-2
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(true_inverse.reshape((N_pts,)*2))
    ax = plt.gca()
    g=plt.imshow(true_inverse.reshape((N_pts,)*2).transpose(-1,-2), origin='lower')
    b=plt.colorbar(g)
    b.ax.tick_params(labelsize = ax.yaxis.get_tick_params()['labelsize'])
    plt.title('True Inverse Solution', fontsize=20)
    os.makedirs(folder, exist_ok=True)
    plt.savefig(os.path.join(folder, 'true_inverse_solution.png'), bbox_inches='tight')
    true_PDEsol = solve_Darcy(darcy.X_domain, mesh_size=mesh_size, plot=False, resolve=True)
    
    # Define model
    class QEPsolver(gpytorch.models.ApproximateQEP):
        def __init__(self, pde, num_inducing=512):#, likelihood=None):
            self.power = POWER
            self.pde = pde
            input_dims = self.pde.dim
            output_dims = 1+input_dims*2
            
            # inducing_points = torch.randn(2, num_inducing, input_dims)
            # inducing_points = lims[0] + torch.rand(2, num_inducing, input_dims) * lims.diff(dim=0)
            inducing_points = darcy_X[torch.randperm(darcy_X.size(0))[:num_inducing]].unsqueeze(0).repeat(2,1,1)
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
    
    # likelihood = gpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=1+darcy.dim*2, power=POWER)  # Value + Derivative
    # likelihood.expected_log_prob = lambda target, input: -darcy.loss(input.mean, input.power)[0]
    # likelihood.expected_log_prob = lambda target, input: -darcy.loss(input.rsample(torch.Size([10])), input.power)[0]
    likelihood = gpytorch.likelihoods.QExponentialLikelihood(power=POWER, noise_constraint=gpytorch.constraints.Interval(1e-3,1.0))
    likelihood._shaped_noise_covar = lambda _: DiagLinearOperator(torch.cat([likelihood.noise*torch.ones(darcy.Nd+darcy.Nb, device=likelihood.noise.device),
                                                                             darcy.gamma**2*torch.ones(darcy.No, device=likelihood.noise.device)]))
    likelihood.noise = torch.tensor(.01)
    model = QEPsolver(pde=darcy)#, likelihood=likelihood)
    # model.covar_module.base_kernel.lengthscale = torch.tensor([.2, .2])
    model.covar_module.base_kernel.lengthscale = torch.tensor([[.4, .4],[.4, .4]]).unsqueeze(1)
    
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
    training_iter = 1000
    
    # Find optimal model hyperparameters
    model.train()
    likelihood.train()
    
    loss_list = []
    a_err_list = [[] for _ in range(3)]
    a_rle_list = [[] for _ in range(3)]
    u_err_list = [[] for _ in range(3)]
    u_rle_list = [[] for _ in range(3)]
    time_ = timeit.default_timer()
    for i in range(training_iter):
        variational_ngd_optimizer.zero_grad()
        hyperparameter_optimizer.zero_grad()
        with gpytorch.settings.cholesky_jitter(double_value=1e-3):
            output = model(darcy_X)
            # loss = -mll(output, None).sum() #- output.log_prob(torch.zeros_like(output.mean))/darcy_X.shape[0]
            # if i==0:
            u0 = output.mean.detach().clone()
            linrz = None
            new_mean, new_cov = model.pde.propagate_distribution(output.mean, output._covar, u0, linrz, model.base_kernel._interleaved)
            # new_var = new_cov.diagonal(); new_var[-model.pde.No:] = model.pde.gamma**2
            # new_cov = DiagLinearOperator(new_var)
            loss = -mll(gpytorch.distributions.MultivariateQExponential(new_mean, new_cov, power=output.power), 
                        torch.cat([model.pde.rhs_f, model.pde.bdy_g, model.pde.obs_v.to(device)],-1)).sum() #- output.log_prob(torch.zeros_like(output.mean)).sum()#/darcy_X.shape[0]
        loss.backward()
        variational_ngd_optimizer.step()
        hyperparameter_optimizer.step()
        # u0 = output.mean.detach().clone()
        # linrz = model.pde.linearization(u0)
        loss_list.append(loss.item())
        diff_a = true_inverse - darcy.extract_solution(u0)[0][-2].detach().cpu()
        a_err_list[0].append(diff_a.abs().mean().item()) # MAE
        a_rle_list[0].append(diff_a.abs().sum().item()/true_inverse.abs().sum().item())
        a_err_list[1].append(diff_a.square().mean().item()) # MSE
        a_rle_list[1].append(diff_a.square().sum().sqrt().item()/true_inverse.square().sum().sqrt().item())
        a_err_list[2].append(diff_a.abs().max().item())
        a_rle_list[2].append(diff_a.abs().max().item()/true_inverse.abs().max().item())
        diff_u = true_PDEsol - darcy.extract_solution(u0)[0][0].detach().cpu()
        u_err_list[0].append(diff_u.abs().mean().item()) # MAE
        u_rle_list[0].append(diff_u.abs().sum().item()/true_PDEsol.abs().sum().item())
        u_err_list[1].append(diff_u.square().mean().item()) # MSE
        u_rle_list[1].append(diff_u.square().sum().sqrt().item()/true_PDEsol.square().sum().sqrt().item())
        u_err_list[2].append(diff_u.abs().max().item())
        u_rle_list[2].append(diff_u.abs().max().item()/true_PDEsol.abs().max().item())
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
    # os.makedirs(folder, exist_ok=True)
    torch.save({'optim_model': optim_model, 
                'optim_likelihood': optim_likelihood,
                'final_model': model.state_dict(), 
                'final_likelihood': likelihood.state_dict()}, 
               os.path.join(folder,'inverse_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_seed'+str(seed)+'_NGD.dat'))
    
    # # Set into eval mode
    # # model.load_state_dict(model)
    # # likelihood.load_state_dict(likelihood)
    # model.eval()
    # likelihood.eval()
    #
    # # # Test points
    # # N_dom, N_bdy, N_obs = 900, 100, N_obs
    # # darcy.sampled_pts(N_dom, N_bdy, N_obs)
    # # darcy_X = torch.cat([darcy.X_domain,darcy.X_boundary]).type(torch.float).to(device)
    # #
    # # # Make predictions
    # # with gpytorch.settings.fast_pred_var():
    # #     pred_m, pred_v = model.predict(darcy_X)
    # with gpytorch.settings.cholesky_jitter(double_value=1e-3):
    #     output = model(darcy_X)
    # pred_m, pred_v = output.mean, output.variance
    #
    # # plot
    # fig, axes = plt.subplots(1,3, figsize=(20,5))
    # N_pts = int(np.sqrt(darcy.Nd+darcy.Nb))-2
    #
    # # import os
    # # os.makedirs(folder, exist_ok=True)
    # # import matplotlib.pyplot as plt
    # # inducing points
    # induc_pts = model.variational_strategy.inducing_points.detach().cpu()
    # # PDE solution
    # u = darcy.extract_solution(pred_m)[0][0].detach().cpu()
    # axes.flat[0].tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(u.reshape((N_pts,)*2), ax=axes.flat[0])
    # axes.flat[0].autoscale(False)
    # axes.flat[0].scatter(induc_pts[0,:,0],induc_pts[0,:,1], marker='x')
    # # axes.flat[0].set_xlim(domain[0]); axes.flat[0].set_ylim(domain[1])
    # axes.flat[0].set_title('PDE Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=18)
    # # inverse solution
    # a = darcy.extract_solution(pred_m)[0][-2].detach().cpu()
    # axes.flat[1].tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(a.reshape((N_pts,)*2), ax=axes.flat[1])
    # axes.flat[1].autoscale(False)
    # axes.flat[1].scatter(induc_pts[1,:,0],induc_pts[1,:,1], marker='x')
    # axes.flat[1].set_title('Inverse Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=18)
    # # uncertainty
    # w = darcy.extract_solution(pred_v)[0][-2].detach().cpu()
    # axes.flat[2].tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(w.reshape((N_pts,)*2), ax=axes.flat[2])
    # axes.flat[2].autoscale(False)
    # axes.flat[2].scatter(model.pde.obs_p[:,0],model.pde.obs_p[:,1], marker='o', color='r', s=3)
    # axes.flat[2].set_title('Uncertainty of Inverse Solution (q='+str(round(POWER.cpu().item(),1))+')', fontsize=14)
    # # save
    # plt.savefig(os.path.join(folder, 'inverse_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.png'), bbox_inches='tight')
    
    
    # plt.figure(figsize=(6,5))
    # # inducing points
    # induc_pts = model.variational_strategy.inducing_points.detach().cpu()
    # # PDE solution
    # u = darcy.extract_solution(pred_m)[0][0].detach().cpu()
    # plt.tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(u.reshape((N_pts,)*2))
    # plt.autoscale(False)
    # plt.scatter(induc_pts[0,:,0],induc_pts[0,:,1], marker='x')
    # # axes.flat[0].set_xlim(domain[0]); axes.flat[0].set_ylim(domain[1])
    # plt.title('PDE Solution (24x24)', fontsize=18)
    # plt.savefig(os.path.join(folder, 'pde_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD_24x24.png'), bbox_inches='tight')
    #
    # plt.figure(figsize=(6,5))
    # # inverse solution
    # a = darcy.extract_solution(pred_m)[0][-2].detach().cpu()
    # plt.tick_params(axis='both', which='major', labelsize=15)
    # darcy.plot_solution(a.reshape((N_pts,)*2))
    # plt.autoscale(False)
    # plt.scatter(induc_pts[1,:,0],induc_pts[1,:,1], marker='x')
    # plt.title('Inverse Solution (24x24)', fontsize=18)
    # plt.savefig(os.path.join(folder, 'inverse_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD_24x24.png'), bbox_inches='tight')
    
    
    # summarize errors
    a_err = np.array(a_err_list)
    a_rle = np.array(a_rle_list)
    print('Errors in inverse solution:\n')
    print('MAE : {}, MSE : {}, and L-inf error: {}'.format(*a_err[:,-1]))
    print('Relative error in L1 norm: {}, L2 norm: {}, and L-inf norm: {}'.format(*a_rle[:,-1]))
    u_err = np.array(u_err_list)
    u_rle = np.array(u_rle_list)
    print('Errors in PDE solution:\n')
    print('MAE : {}, MSE : {}, and L-inf error: {}'.format(*u_err[:,-1]))
    print('Relative error in L1 norm: {}, L2 norm: {}, and L-inf norm: {}'.format(*u_rle[:,-1]))
    
    # save to file
    err_inverse = np.concatenate([a_err, a_rle])
    err_pde = np.concatenate([u_err, u_rle])
    np.savez(os.path.join(folder,'inverse_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD_seed'+str(seed)+'.npz'), err_inverse=err_inverse, err_pde=err_pde, loss_hist=np.array(loss_list))
    stats = np.array([*a_err[:,-1], *a_rle[:,-1], time_])
    stats = np.array([seed,'q='+str(round(POWER.cpu().item(),1))]+[np.array2string(r, precision=4) for r in stats])[None,:]
    header = ['seed', 'Method', 'MAE', 'MSE', 'ERRinf', 'RLE1', 'RLE2', 'RLEinf', 'time']
    f_name = os.path.join(folder,'inverse_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.txt')
    with open(f_name,'ab') as f:
        np.savetxt(f,stats,fmt="%s",delimiter=',',header=','.join(header) if seed==2025 else '')
    stats = np.array([*u_err[:,-1], *u_rle[:,-1], time_])
    stats = np.array([seed,'q='+str(round(POWER.cpu().item(),1))]+[np.array2string(r, precision=6) for r in stats])[None,:]
    header = ['seed', 'Method', 'MAE', 'MSE', 'ERRinf', 'RLE1', 'RLE2', 'RLEinf', 'time']
    f_name = os.path.join(folder,'pde_darcy_QEP_q'+str(round(POWER.cpu().item(),1))+'_NGD.txt')
    with open(f_name,'ab') as f:
        np.savetxt(f,stats,fmt="%s",delimiter=',',header=','.join(header) if seed==2025 else '')
    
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