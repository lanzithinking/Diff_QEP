"Solve elliptic equation with finite element method"

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

def solve_elliptic(query_pts=None, mesh_size=[25, 25], plot=False, resolve=False, folder='./results', device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if os.path.exists(os.path.join(folder,'observations.pt')) and not resolve:
        loaded = torch.load(os.path.join(folder,'observations.pt'), map_location=device)
        print('Observations loaded!')
        return loaded['query_points'].cpu(), loaded['query_solutions']
    else:
        print('Solve PDE to obtain observations...')
        os.makedirs(folder, exist_ok=True)
        
        # Mesh parameters
        nx, ny = mesh_size #25, 25
        # hx, hy = 1.0 / nx, 1.0 / ny
        x = torch.linspace(0, 1, nx + 1)
        y = torch.linspace(0, 1, ny + 1)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        
        # Flattened coordinates
        points = torch.stack([X.flatten(), Y.flatten()], dim=1)
        # num_points = points.shape[0]
        
        # Helper to convert 2D idx to 1D idx
        def idx(i, j): return i * (ny + 1) + j
        
        # Compute a(x)
        def a_fn(x):
            x1, x2 = x[:, 0], x[:, 1]
            s = torch.sin(2 * np.pi * x1) + torch.sin(2 * np.pi * x2)
            return torch.log(torch.exp(s) + torch.exp(-s))
        
        # Compute gradient of a(x)
        def grad_a_fn(x):
            x.requires_grad_(True)
            a = a_fn(x)
            grad = torch.autograd.grad(a, x, torch.ones_like(a), create_graph=True)[0]
            x.requires_grad_(False)
            return grad
        
        # Build stiffness matrix and load vector
        N = (nx + 1) * (ny + 1)
        K = lil_matrix((N, N))
        F = np.zeros(N)
        
        # Local element stiffness matrix and nodes
        for i in range(nx):
            for j in range(ny):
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
        for i in range(nx + 1):
            for j in range(ny + 1):
                if i == 0 or i == nx or j == 0 or j == ny:
                    boundary_nodes.append(idx(i, j))
        
        interior = np.setdiff1d(np.arange(N), boundary_nodes)
        
        K = K.tocsr()
        K_interior = K[interior, :][:, interior]
        F_interior = F[interior]
        
        # Solve
        u = np.zeros(N)
        u_interior = spsolve(K_interior, F_interior)
        u[interior] = u_interior
        
        if plot:
            # Plot solution
            U = u.reshape((nx + 1, ny + 1))
            plt.figure(figsize=(6,5))
            plt.tick_params(axis='both', which='major', labelsize=15)
            plt.contourf(X, Y, U)#, 100, cmap='inferno')
            clb = plt.colorbar()
            clb.ax.tick_params(labelsize=15)
            plt.title("FEM Solution", fontsize=20)
            # plt.xlabel("x_1", fontsize=18)
            # plt.ylabel("x_2", fontsize=18)
            # plt.show()
            # os.makedirs(folder, exist_ok=True)
            # plt.savefig(os.path.join(folder,'elliptic_FEM.png'), bbox_inches='tight')
        
        
        # interpolate to specified locations
        from matplotlib.tri import Triangulation
        
        # Build triangulation for interpolation
        triangles = []
        for i in range(nx):
            for j in range(ny):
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
        from matplotlib.tri import LinearTriInterpolator
        
        interpolator = LinearTriInterpolator(triang, u)
        # u_query = interpolator(x_rand[:, 0], x_rand[:, 1])
        u_query = interpolator(query_pts[:, 0], query_pts[:, 1])
        u_query = torch.from_numpy(u_query)
        
        # # Display the results
        # print("Random points and interpolated u(x):")
        # for i in range(num_query):
        #     print(f"x = {x_rand[i]} -> u(x) ≈ {u_query[i].item():.6f}")
        
        if plot:
            plt.scatter(query_pts[:, 0], query_pts[:, 1], marker='o', color='r')
            plt.savefig(os.path.join(folder,'elliptic_FEM.png'), bbox_inches='tight')
        
        if resolve:
            return u_query
        else:
            # save
            observations = {'query_points':query_pts, 'query_solutions':u_query}
            torch.save(observations, os.path.join(folder,'observations.pt'))
        
        return query_pts, u_query.to(device)

if __name__ == '__main__':
    solution(plot=True)