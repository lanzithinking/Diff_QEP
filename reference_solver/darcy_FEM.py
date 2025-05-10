"Solve elliptic equation with finite element method"
"""
-div(a(x,y) * u(x,y)) = 1, (x, y) in [0,1]x[0,1]
    u(x, y) = 0, (x, y) in {0,1}x[0,1] or [0,1]x{0,1}
"""

import torch, numpy as np
from matplotlib.tri import Triangulation, LinearTriInterpolator
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

# Compute a(x)
def a_fn(x):
    x1, x2 = x.T
    s = torch.sin(2 * np.pi * x1) + torch.sin(2 * np.pi * x2)
    return torch.log(torch.exp(s) + torch.exp(-s))
    
# Compute gradient of a(x)
def grad_a_fn(x):
    x.requires_grad_(True)
    a = a_fn(x)
    grad = torch.autograd.grad(a, x, torch.ones_like(a), create_graph=True)[0]
    x.requires_grad_(False)
    return grad


def solution(mesh=25, query_pts=None):
    # Mesh parameters
    # hx, hy = 1.0 / nx, 1.0 / ny
    x = torch.linspace(0, 1, mesh + 1)
    y = torch.linspace(0, 1, mesh + 1)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    
    # Flattened coordinates
    points = torch.stack([X.flatten(), Y.flatten()], dim=1)
    # num_points = points.shape[0]
    
    # Helper to convert 2D idx to 1D idx
    def idx(i, j): return i * (mesh + 1) + j
    

    # Build stiffness matrix and load vector
    N = (mesh + 1) * (mesh + 1)
    K = lil_matrix((N, N))
    F = np.zeros(N)
    
    # Local element stiffness matrix and nodes
    for i in range(mesh):
        for j in range(mesh):
            # Nodes of the square element (two triangles)
            n0 = idx(i, j)
            n1 = idx(i + 1, j)
            n2 = idx(i, j + 1)
            n3 = idx(i + 1, j + 1)
    
            triangles = [(n0, n1, n2), (n1, n3, n2)]
    
            for tri in triangles:
                pts = points[list(tri)]
                area = 0.5 * abs(torch.linalg.det(torch.tensor([
                    [pts[1][0] - pts[0][0], pts[2][0] - pts[0][0]],
                    [pts[1][1] - pts[0][1], pts[2][1] - pts[0][1]],
                ]))).item()
    
                # Barycentric coordinates gradients
                ones = torch.ones((3, 1))
                A = torch.cat((pts, ones), dim=1)
                grads = torch.linalg.inv(A)[:2, :]  # ∇φ_i for i=0,1,2
    
                # Midpoint for quadrature
                xm = pts.mean(dim=0, keepdim=True)
                a_val = a_fn(xm).item()
                grad_a_val = grad_a_fn(xm).detach().numpy()[0]
    
                # Stiffness matrix assembly
                for m in range(3):
                    for n in range(3):
                        grad_phi_m = grads[:, m].numpy()
                        grad_phi_n = grads[:, n].numpy()
                        phi_n = 1.0 / 3.0  # Approximation at midpoint
                        val = (
                            np.exp(a_val) *
                            (np.dot(grad_a_val, grad_phi_m) * phi_n + np.dot(grad_phi_m, grad_phi_n))
                        ) * area
                        K[tri[m], tri[n]] += val
    
                # RHS load vector
                for m in range(3):
                    F[tri[m]] += 1.0 * area / 3.0  # Constant RHS with midpoint quadrature
    
    # Apply Dirichlet boundary conditions
    boundary_nodes = []
    for i in range(mesh + 1):
        for j in range(mesh + 1):
            if i == 0 or i == mesh or j == 0 or j == mesh:
                boundary_nodes.append(idx(i, j))
    
    interior = np.setdiff1d(np.arange(N), boundary_nodes)
    
    K = K.tocsr()
    K_interior = K[interior, :][:, interior]
    F_interior = F[interior]
    
    # Solve
    u = np.zeros(N)
    u_interior = spsolve(K_interior, F_interior)
    u[interior] = u_interior
    
    # interpolate to specified locations
    
    # Build triangulation for interpolation
    triangles = []
    for i in range(mesh):
        for  j in range(mesh):
            n0 = idx(i, j)
            n1 = idx(i + 1, j)
            n2 = idx(i, j + 1)
            n3 = idx(i + 1, j + 1)
            triangles.append([n0, n1, n2])
            triangles.append([n1, n3, n2])
    
    points_np = points.numpy()
    triang = Triangulation(points_np[:, 0], points_np[:, 1], np.array(triangles))
    
    # Generate a few random points in the unit square
    # num_query = 5
    # x_rand = np.random.rand(num_query, 2)
    if query_pts is None: query_pts = points
    
    # Interpolate using linear triangles
    interpolator = LinearTriInterpolator(triang, u)
    # u_query = interpolator(x_rand[:, 0], x_rand[:, 1])
    u_query = interpolator(query_pts[:, 0], query_pts[:, 1])
    return torch.from_numpy(u_query)


if __name__ == '__main__':
    print(solution(25).reshape(26, 26))