#%%

import torch
import hamiltorch
import matplotlib.pyplot as plt
import torch.nn as nn
import numpy as np
import util

import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, 'test')
from eikonal.eikonal_CH_transform import solve_Eikonal
torch.set_default_dtype(torch.float64)

# device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# model
class Net(nn.Module):

    def __init__(self, layer_sizes, activation=torch.tanh):
        super(Net, self).__init__()
        self.layer_sizes = layer_sizes
        self.layer_list = []
        self.activation = activation

        self.l1 = nn.Linear(layer_sizes[0], layer_sizes[1])
        self.l2 = nn.Linear(layer_sizes[1], layer_sizes[2])
        self.l3 = nn.Linear(layer_sizes[2], layer_sizes[3])
        self.l4 = nn.Linear(layer_sizes[3], layer_sizes[4])
        self.l5 = nn.Linear(layer_sizes[4], layer_sizes[5])
        self.l6 = nn.Linear(layer_sizes[5], layer_sizes[6])

    def forward(self, x):
        x = self.l1(x)
        x = self.activation(x)
        x = self.l2(x)
        x = self.activation(x)
        x = self.l3(x)
        x = self.activation(x)
        x = self.l4(x)
        x = self.activation(x)
        x = self.l5(x)
        x = self.activation(x)
        x = self.l6(x)
        return x



def model_loss(data, fmodel, params_unflattened, tau_likes, gradients, params_single=None):
    x_u = data['x_u']
    y_u = data['y_u']
    pred_u = fmodel[0](x_u, params=params_unflattened[0])
    ll = - 0.5 * tau_likes[0] * ((pred_u - y_u) ** 2).sum(0)
    x_f = data['x_f']
    x_f = x_f.detach().requires_grad_()
    u = fmodel[0](x_f, params=params_unflattened[0])
    Du = gradients(u, x_f)[0]
    u_x, u_y = Du[:,0:1], Du[:,1:2]
    u_xx = gradients(u_x, x_f)[0][:,0:1]
    u_yy = gradients(u_y, x_f)[0][:,1:2]
    pred_f = (u_x**2 + u_y**2) - epsilon*(u_xx+u_yy) 
    y_f = data['y_f']
    ll = ll - 0.5 * tau_likes[1] * ((pred_f - y_f) ** 2).sum(0)
    output = [pred_u,pred_f]

    if torch.cuda.is_available():
        del x_u, y_u, x_f, y_f, u, u_x, u_y, u_xx, u_yy, pred_u, pred_f
        torch.cuda.empty_cache()

    return ll, output




# hyperparameters

prior_std = 1
like_std = 0.1
step_size = 0.001
burn = 200
num_samples = 400
L = 100
layer_sizes = [2,200,200,200,200,200,1]
activation = torch.tanh
pde = True
pinns = True
epochs = 5000
tau_priors = 1/prior_std**2
tau_likes = 1/like_std**2

N_tr_f = 500
N_tr_b = 25
N_val = 100


# PDE
epsilon = 0.1
lb = 0
ub = 1




data = {}
xb = torch.linspace(lb,ub,N_tr_b)
data['x_f'] = torch.cartesian_prod(xb[1:-1], xb[1:-1])
data['y_f'] = torch.ones(data['x_f'].shape[0], 1)
xb = torch.cartesian_prod(xb,xb)
data['x_u'] = xb[torch.sum((xb==1) + (xb==0),1).bool(),:]
data['y_u'] = torch.zeros(data['x_u'].shape[0], 1)


data_val = {}
xu = torch.linspace(lb,ub,N_val)
data_val['x_u'] = torch.cartesian_prod(xu,xu)
data_val['y_u'] = torch.zeros(N_val, N_val)
data_val['y_u'][1:-1, 1:-1] = torch.from_numpy(solve_Eikonal(N_val-2, epsilon).reshape(N_val-2, N_val-2))
data_val['y_u'] = data_val['y_u'].reshape(-1, 1)
data_val['x_f'] = torch.cartesian_prod(xu,xu)
data_val['y_f'] = torch.ones(data_val['x_f'].shape[0], 1)

for d in data:
    data[d] = data[d].to(device)
for d in data_val:
    data_val[d] = data_val[d].to(device)


def draw(pred_list_u, seed):
    u_val = data_val['y_u'].cpu().numpy()
    pred_mean_u = pred_list_u.mean(0).reshape(N_val,N_val)
    xx, yy = np.meshgrid(np.linspace(lb, ub, N_val), np.linspace(lb, ub, N_val))
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    plt.contourf(xx, yy, pred_mean_u)
    clb = plt.colorbar()
    clb.ax.tick_params(labelsize=15)
    plt.title("Solution (B-PINN)", fontsize=20)
    plt.savefig(f'image/bpinn_pred-{seed}.png', dpi=300)

    error = (pred_mean_u - u_val.reshape(N_val,N_val))
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    plt.contourf(xx, yy, error)
    clb = plt.colorbar()
    clb.ax.tick_params(labelsize=15)
    plt.title("Error (B-PINN)", fontsize=20)
    plt.savefig(f'image/bpinn_error-{seed}.png', dpi=300)

    twostd = 2*pred_list_u.std(0).reshape(N_val,N_val)
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    plt.contourf(xx, yy, twostd)
    clb = plt.colorbar()
    clb.ax.tick_params(labelsize=15)
    plt.title("Uncertainty (B-PINN)", fontsize=20)
    plt.savefig(f'image/bpinn_uq-{seed}.png', dpi=300)
    plt.close('all')

    with open(f'csv/Bpinn-eikonal.csv', 'a') as f:
        print(f"{seed},"
            f"{abs(error).mean()},"
            f"{(error**2).mean()},"
            f"{abs(error).sum() / abs(u_val).sum()},"
            f"{((error**2).sum()  / (u_val**2).sum())**0.5},"
            f"{abs(error).max() / abs(u_val).max()}",
        file=f)

def main(seed=0):
    hamiltorch.set_random_seed(seed)
    net_u = Net(layer_sizes, activation).to(device)
    nets = [net_u]

    # sampling

    params_hmc = util.sample_model_bpinns(nets, data, model_loss=model_loss, num_samples=num_samples, num_steps_per_sample=L, step_size=step_size, burn=burn, tau_priors=tau_priors, tau_likes=tau_likes, device=device, pde=pde, pinns=pinns, epochs=epochs)

    pred_list, log_prob_list = util.predict_model_bpinns(nets, params_hmc, data_val, model_loss=model_loss, tau_priors=tau_priors, tau_likes=tau_likes, pde = pde)

    print('\nExpected validation log probability: {:.3f}'.format(torch.stack(log_prob_list).mean()))

    pred_list_u = pred_list[0].cpu().numpy()
    pred_list_f = pred_list[1].cpu().numpy()
    draw(pred_list_u, seed)



if __name__ == "__main__":
    for seed in range(10):
        main(seed)