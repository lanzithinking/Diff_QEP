"""
read data from FNO Darcy data
"""
import scipy.io as spio
import torch

def read_data(loc='./data/piececonst_r241_N1024_smooth1.mat', idx=2):
    # load data
    loaded = spio.loadmat(loc)
    
    coeff = loaded['coeff'][idx]
    solution = loaded['sol'][idx]
    
    return torch.tensor(coeff), torch.tensor(solution)

def interp_f(matrix, **kwargs):
    if matrix.ndim==2: matrix = matrix.unsqueeze(0).unsqueeze(0)
    
    import torch.nn.functional as F
    def f(x):
        assert x.shape[-1] == 2, "Points must be 2D coordinates in [0,1]^2"
        # Normalize x from [0,1] to [-1,1]
        x_norm = 2 * x - 1  # (..., 2)
        # grid_sample expects grid of shape (1, H_out, W_out, 2)
        grid = x_norm.view(1, -1, 1, 2)
        # Interpolate
        interpolated = F.grid_sample(matrix, grid, align_corners=True, **kwargs)
        # Output shape: (1, 1, num_points, 1) → flatten to (num_points,)
        return interpolated.view(-1)
    return f

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    # read data
    coeff, solution = read_data()
    
    # # convert to function
    # coeff_f = interp_f(coeff)
    # sol_f = interp_f(solution) 
    #
    # # create mesh
    # nx = ny = 100
    # x = torch.linspace(0,1, nx)
    # y = torch.linspace(0,1, ny)
    # xx, yy = torch.meshgrid(x, y, indexing='xy')
    # pts = torch.column_stack((xx.flatten(), yy.flatten()))
    # coeff = coeff_f(pts).reshape(nx, ny)
    # solution = sol_f(pts).reshape(nx, ny)
    
    # plot
    fig, ax = plt.subplots(1, 2, figsize=(10,4))
    
    coef = ax[0].imshow(coeff, origin='lower', extent=[0, 1, 0, 1])
    ax[0].set_title('true coefficient')
    ax[0].set_aspect('auto')
    plt.colorbar(coef, ax=ax[0])
    
    sol = ax[1].imshow(solution, origin='lower', extent=[0, 1, 0, 1])
    # sol = ax[1].contourf(xx, yy, solution)
    ax[1].set_title('PDE solution')
    ax[1].set_aspect('auto')
    plt.colorbar(sol, ax=ax[1])
    
    # plt.show()
    import os
    os.makedirs('./results', exist_ok=True)
    plt.savefig('./results/truth_originalresolution.png', bbox_inches='tight')
