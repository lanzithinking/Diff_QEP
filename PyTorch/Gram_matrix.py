import torch
from kernels import Gaussian_kernel

def Gram_matrix_assembly(X_domain, X_boundary, K:Gaussian_kernel):
    assert(X_domain.dtype == X_boundary.dtype)
    assert(X_domain.shape[1] == X_boundary.shape[1])

    N_domain = X_domain.shape[0]
    N_boundary = X_boundary.shape[0]

    Xd0 = X_domain[:, 0]
    Xd1 = X_domain[:, 1]

    Xdb0 = torch.cat([Xd0, X_boundary[:, 0]])
    Xdb1 = torch.cat([Xd1, X_boundary[:, 1]])

    Theta = torch.zeros((4*N_domain + N_boundary, 4*N_domain + N_boundary),
                        dtype=X_domain.dtype)

    # interior -- interior interactions
    vars = dict(
        x1 = torch.tile(Xd0, (N_domain, 1)).T.flatten().requires_grad_(True),
        x2 = torch.tile(Xd1, (N_domain, 1)).T.flatten().requires_grad_(True),
        y1 = torch.tile(Xd0, (N_domain, 1)).flatten().requires_grad_(True),
        y2 = torch.tile(Xd1, (N_domain, 1)).flatten().requires_grad_(True))
    Theta[:N_domain, :N_domain] =\
        K.D_kappa(['x1', 'y1'], vars).detach().reshape(N_domain, N_domain)
    Theta[:N_domain, N_domain:2*N_domain] =\
        K.D_kappa(['x1', 'y2'], vars).detach().reshape(N_domain, N_domain)
    Theta[:N_domain, 2*N_domain:3*N_domain] =\
        K.D_kappa(['x1', 'y2', 'y2'], vars).detach().reshape(N_domain, N_domain)
    Theta[N_domain:2*N_domain, N_domain:2*N_domain] =\
        K.D_kappa(['x2', 'y2'], vars).detach().reshape(N_domain, N_domain)
    Theta[N_domain:2*N_domain, 2*N_domain:3*N_domain] =\
        K.D_kappa(['x2', 'y2', 'y2'], vars).detach().reshape(N_domain, N_domain)
    Theta[2*N_domain:3*N_domain, 2*N_domain:3*N_domain] =\
        K.D_kappa(['x2', 'x2', 'y2', 'y2'], vars).detach().reshape(N_domain, N_domain)
    
    # interior v.s. interior+boundary interactions
    vars = dict(
        x1 = torch.tile(Xd0, (N_domain + N_boundary, 1)).T.flatten().requires_grad_(True),
        x2 = torch.tile(Xd1, (N_domain + N_boundary, 1)).T.flatten().requires_grad_(True),
        y1 = torch.tile(Xdb0, (N_domain, 1)).flatten().requires_grad_(True),
        y2 = torch.tile(Xdb1, (N_domain, 1)).flatten().requires_grad_(True))
    Theta[:N_domain, 3*N_domain:] =\
        K.D_kappa(['x1'], vars).detach().reshape(N_domain, N_domain + N_boundary)
    Theta[N_domain:2*N_domain, 3*N_domain:] =\
        K.D_kappa(['x2'], vars).detach().reshape(N_domain, N_domain + N_boundary)
    Theta[2*N_domain:3*N_domain, 3*N_domain:] =\
        K.D_kappa(['x2', 'x2'], vars).detach().reshape(N_domain, N_domain + N_boundary)

    # interior+boudary -- interior+bpundary interactions
    vars = dict(
        x1 = torch.tile(Xdb0, (N_domain + N_boundary, 1)).T.flatten(),
        x2 = torch.tile(Xdb1, (N_domain + N_boundary, 1)).T.flatten(),
        y1 = torch.tile(Xdb0, (N_domain + N_boundary, 1)).flatten(),
        y2 = torch.tile(Xdb1, (N_domain + N_boundary, 1)).flatten())
    Theta[3*N_domain:, 3*N_domain:] =\
        K.kappa(**vars).reshape(N_domain + N_boundary, N_domain + N_boundary)
    
    # Symmetrize
    Theta = Theta + Theta.T
    Theta[:N_domain, :N_domain] /= 2
    Theta[N_domain:2*N_domain, N_domain:2*N_domain] /= 2
    Theta[2*N_domain:3*N_domain, 2*N_domain:3*N_domain] /= 2
    Theta[3*N_domain:, 3*N_domain:] /= 2
    return Theta