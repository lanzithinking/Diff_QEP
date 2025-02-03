import torch
from kernels import Gaussian_kernel
SUPPORTED_EQUATIONS = ['Advection', 'Burgers', 'Eikonal', 'Nonlinear_Elliptic']


def data_preprocess(X_domain, X_boundary):
    assert(X_domain.dtype == X_boundary.dtype)
    assert(X_domain.shape[1] == X_boundary.shape[1])

    Nd = X_domain.shape[0]
    Nb = X_boundary.shape[0]

    # interior + boundary points coordinates
    Xdb = torch.cat([X_domain, X_boundary], dim=0)

    # interior -- interior interactions (dd)
    dd = dict(
        x1 = torch.tile(X_domain[:, 0], (Nd, 1)).T.flatten().requires_grad_(True),
        x2 = torch.tile(X_domain[:, 1], (Nd, 1)).T.flatten().requires_grad_(True),
        y1 = torch.tile(X_domain[:, 0], (Nd, 1)).flatten().requires_grad_(True),
        y2 = torch.tile(X_domain[:, 1], (Nd, 1)).flatten().requires_grad_(True))
    
    # interior v.s. interior+boundary interactions (ddb)
    db = dict(
        x1 = torch.tile(X_domain[:, 0], (Nd + Nb, 1)).T.flatten().requires_grad_(True),
        x2 = torch.tile(X_domain[:, 1], (Nd + Nb, 1)).T.flatten().requires_grad_(True),
        y1 = torch.tile(Xdb[:, 0], (Nd, 1)).flatten().requires_grad_(True),
        y2 = torch.tile(Xdb[:, 1], (Nd, 1)).flatten().requires_grad_(True))

    # interior+boudary -- interior+boundary interactions (dbdb)
    vars = dict(
        x1 = torch.tile(Xdb[:, 0], (Nd + Nb, 1)).T.flatten(),
        x2 = torch.tile(Xdb[:, 1], (Nd + Nb, 1)).T.flatten(),
        y1 = torch.tile(Xdb[:, 0], (Nd + Nb, 1)).flatten(),
        y2 = torch.tile(Xdb[:, 1], (Nd + Nb, 1)).flatten())

    return dd, db, vars


def Gram_matrix_assembly(X_domain, X_boundary, eqn:str, K:Gaussian_kernel):
    assert(eqn in SUPPORTED_EQUATIONS)

    Nd = X_domain.shape[0]
    Nb = X_boundary.shape[0]
    dd, db, vars = data_preprocess(X_domain, X_boundary)

    if eqn == 'Advection':
        Theta = torch.zeros((3*Nd + Nb, 3*Nd + Nb), dtype=X_domain.dtype)
        # interior v.s. interior
        Theta[:Nd, :Nd] = K.D_kappa(['x1', 'y1'], dd).reshape(Nd, Nd)
        Theta[:Nd, Nd:2*Nd] = K.D_kappa(['x1', 'y2'], dd).reshape(Nd, Nd)
        Theta[Nd:2*Nd, Nd:2*Nd] = K.D_kappa(['x2', 'y2'], dd).reshape(Nd, Nd)
        # interior v.s. interior+boundary
        Theta[:Nd, 2*Nd:] = K.D_kappa(['x1'], db).reshape(Nd, Nd + Nb)
        Theta[Nd:2*Nd, 2*Nd:] = K.D_kappa(['x2'], db).reshape(Nd, Nd + Nb)
        # interior+boundary v.s. interior+boundary
        Theta[2*Nd:, 2*Nd:] = K.kappa(**vars).reshape(Nd + Nb, Nd + Nb)
        # Symmetrize
        Theta = (Theta + Theta.T).detach()
        Theta[:Nd, :Nd] /= 2
        Theta[Nd:2*Nd, Nd:2*Nd] /= 2
        Theta[2*Nd:, 2*Nd:] /= 2
    elif eqn == 'Nonlinear_Elliptic':
        Theta = torch.zeros((2*Nd + Nb, 2*Nd + Nb), dtype=X_domain.dtype)
        # interior v.s. interior (Laplace)
        Theta[:Nd, :Nd] = (K.D_kappa(['x1', 'x1', 'y1', 'y1'], dd) +\
                            K.D_kappa(['x1', 'x1', 'y2', 'y2'], dd) +\
                            K.D_kappa(['x2', 'x2', 'y1', 'y1'], dd) +\
                            K.D_kappa(['x2', 'x2', 'y2', 'y2'], dd)).reshape(Nd, Nd)
        # interior+boundary v.s. interior+boundary
        Theta[Nd:, Nd:] = K.kappa(**vars).reshape(Nd + Nb, Nd + Nb)
        # interior v.s. interior+boundary
        Theta[:Nd, Nd:] = (K.D_kappa(['x1', 'x1'], db) + K.D_kappa(['x2', 'x2'], db)).reshape(Nd, Nd + Nb)
        # Symmetrize
        Theta = (Theta + Theta.T).detach()
        Theta[:Nd, :Nd] /= 2
        Theta[Nd:, Nd:] /= 2
    elif eqn == 'Burgers':
        Theta = torch.zeros((4*Nd + Nb, 4*Nd + Nb), dtype=X_domain.dtype)
        # interior v.s. interior
        Theta[:Nd, :Nd] = K.D_kappa(['x1', 'y1'], dd).reshape(Nd, Nd)
        Theta[:Nd, Nd:2*Nd] = K.D_kappa(['x1', 'y2'], dd).reshape(Nd, Nd)
        Theta[:Nd, 2*Nd:3*Nd] = K.D_kappa(['x1', 'y2', 'y2'], dd).reshape(Nd, Nd)
        Theta[Nd:2*Nd, Nd:2*Nd] = K.D_kappa(['x2', 'y2'], dd).reshape(Nd, Nd)
        Theta[Nd:2*Nd, 2*Nd:3*Nd] = K.D_kappa(['x2', 'y2', 'y2'], dd).reshape(Nd, Nd)
        Theta[2*Nd:3*Nd, 2*Nd:3*Nd] = K.D_kappa(['x2', 'x2', 'y2', 'y2'], dd).reshape(Nd, Nd)
        # interior v.s. interior+boundary
        Theta[:Nd, 3*Nd:] = K.D_kappa(['x1'], db).reshape(Nd, Nd + Nb)
        Theta[Nd:2*Nd, 3*Nd:] = K.D_kappa(['x2'], db).reshape(Nd, Nd + Nb)
        Theta[2*Nd:3*Nd, 3*Nd:] = K.D_kappa(['x2', 'x2'], db).reshape(Nd, Nd + Nb)
        # interior+boundary v.s. interior+boundary
        Theta[3*Nd:, 3*Nd:] = K.kappa(**vars).reshape(Nd + Nb, Nd + Nb)
        # Symmetrize
        Theta = (Theta + Theta.T).detach()
        Theta[:Nd, :Nd] /= 2
        Theta[Nd:2*Nd, Nd:2*Nd] /= 2
        Theta[2*Nd:3*Nd, 2*Nd:3*Nd] /= 2
        Theta[3*Nd:, 3*Nd:] /= 2
    elif eqn == 'Eikonal':
        Theta = torch.zeros((4*Nd + Nb, 4*Nd + Nb), dtype=X_domain.dtype)
        # interior v.s. interior
        Theta[:Nd,:Nd] = K.D_kappa(['x1', 'y1'], dd).reshape(Nd, Nd)
        Theta[:Nd, Nd:2*Nd] = K.D_kappa(['x1', 'y2'], dd).reshape(Nd, Nd)
        Theta[Nd:2*Nd, Nd:2*Nd] = K.D_kappa(['x2', 'y2'], dd).reshape(Nd, Nd)
        Theta[2*Nd:3*Nd, 2*Nd:3*Nd] = (K.D_kappa(['x1', 'x1', 'y1', 'y1'], dd) +\
                                    K.D_kappa(['x1', 'x1', 'y2', 'y2'], dd) +\
                                    K.D_kappa(['x2', 'x2', 'y1', 'y1'], dd) +\
                                    K.D_kappa(['x2', 'x2', 'y2', 'y2'], dd)).reshape(Nd, Nd)
        Theta[2*Nd:3*Nd, :Nd] = (K.D_kappa(['x1', 'x1', 'y1'], dd) +\
                                K.D_kappa(['x2', 'x2', 'y1'], dd)).reshape(Nd, Nd)
        Theta[2*Nd:3*Nd, Nd:2*Nd] = (K.D_kappa(['x1', 'x1', 'y2'], dd) +\
                                    K.D_kappa(['x2', 'x2', 'y2'], dd)).reshape(Nd, Nd)
        # interior v.s. interior+boundary
        Theta[:Nd, 3*Nd:] = K.D_kappa(['x1'], db).reshape(Nd, Nd + Nb)
        Theta[Nd:2*Nd, 3*Nd:] = K.D_kappa(['x2'], db).reshape(Nd, Nd + Nb)
        Theta[2*Nd:3*Nd, 3*Nd:] = (K.D_kappa(['x1', 'x1'], db) + K.D_kappa(['x2', 'x2'], db)).reshape(Nd, Nd + Nb)
        # interior+boundary v.s. interior+boundary
        Theta[3*Nd:, 3*Nd:] = K.kappa(**vars).reshape(Nd + Nb, Nd + Nb)
        # Symmetrize
        Theta = (Theta + Theta.T).detach()
        Theta[:Nd, :Nd] /= 2
        Theta[Nd:2*Nd, Nd:2*Nd] /= 2
        Theta[2*Nd:3*Nd, 2*Nd:3*Nd] /= 2
        Theta[3*Nd:, 3*Nd:] /= 2
    return Theta

def construct_Theta_test(X_test, X_domain, X_boundary, eqn:str, K:Gaussian_kernel):
    assert(eqn in SUPPORTED_EQUATIONS)
    
    Nt = X_test.shape[0]
    Nd = X_domain.shape[0]
    Nb = X_boundary.shape[0]

    # interior + boundary points coordinates
    Xdb = torch.cat([X_domain, X_boundary], dim=0)

    # test v.s. interior
    td = dict(
        x1 = torch.tile(X_test[:, 0], (Nd, 1)).T.flatten().requires_grad_(True),
        x2 = torch.tile(X_test[:, 1], (Nd, 1)).T.flatten().requires_grad_(True),
        y1 = torch.tile(X_domain[:, 0], (Nt, 1)).flatten().requires_grad_(True),
        y2 = torch.tile(X_domain[:, 1], (Nt, 1)).flatten().requires_grad_(True))
    
    # test v.s. interior + boundary
    vars = dict(
        x1 = torch.tile(X_test[:, 0], (Nd + Nb, 1)).T.flatten(),
        x2 = torch.tile(X_test[:, 1], (Nd + Nb, 1)).T.flatten(),
        y1 = torch.tile(Xdb[:, 0], (Nt, 1)).flatten(),
        y2 = torch.tile(Xdb[:, 1], (Nt, 1)).flatten())
    
    if eqn == 'Burgers':
        Theta = torch.zeros((Nt, 4*Nd + Nb), dtype=X_test.dtype)
        Theta[:, :Nd] = K.D_kappa(['y1'], td).reshape(Nt, Nd)
        Theta[:, Nd:2*Nd] = K.D_kappa(['y2'], td).reshape(Nt, Nd)
        Theta[:, 2*Nd:3*Nd] = K.D_kappa(['y2', 'y2'], td).reshape(Nt, Nd)
        Theta[:, 3*Nd:] = K.kappa(**vars).reshape(Nt, Nd + Nb)

    return Theta.detach()