import torch

def gradients(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                create_graph=True, only_inputs=True, )[0]

class Gaussian_kernel():
    def __init__(self, sigma):
        if isinstance(sigma, (int, float)):
            self.sigma = torch.tensor([sigma, sigma], dtype=torch.float64)*\
                    torch.sqrt(2 * torch.ones(1, dtype=torch.float64))
        elif len(sigma) == 2:
            self.sigma = torch.tensor(sigma, dtype=torch.float64)
        else:
            raise ValueError('sigma should be either a scalar or a 2-element list')

    def kappa(self, x1, x2, y1, y2):
        r = ((x1 - y1) / self.sigma[0])**2 + ((x2 - y2) / self.sigma[1])**2
        return torch.exp(-r)
    
    def D_kappa(self, dvar, vars):
        return gradients(self.kappa(**vars).sum(), vars[dvar[0]])\
            if len(dvar) == 1\
        else gradients(self.D_kappa(dvar[:-1], vars).sum(), vars[dvar[-1]])