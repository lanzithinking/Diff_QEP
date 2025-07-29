"Solve Allen-Cahn equation via Strang splitting"

import numpy as np
from scipy.integrate import solve_ivp

def solve_AllenCahn(nu=0.01, Nx=100, Nt=200, T=1.0):
    x = np.linspace(-1, 1, Nx, endpoint=False)
    dx = x[1] - x[0]
    dt = T / Nt
    t = np.linspace(0, T, Nt + 1)
    
    # Initial condition
    u = x**2 * np.cos(np.pi * x)
    
    # Allocate storage for u(x,t)
    U = np.zeros((Nt + 1, Nx))
    U[0] = u.copy()
    
    # Fourier wave numbers for periodic Laplacian
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    L_op = -nu * (k**2)  # Linear operator in Fourier space
    
    # === Define nonlinear reaction flow ===
    reaction_rhs = lambda t, u: -5 * u**3 + 5 * u
    
    # === Time stepping with Strang splitting ===
    for n in range(1, Nt + 1):
        # 1. Half-step nonlinear (pointwise)
        u_half = np.zeros_like(u)
        for i in range(Nx):
            sol = solve_ivp(reaction_rhs, [0, dt/2], [u[i]], method='RK45', rtol=1e-6, atol=1e-8)
            u_half[i] = sol.y[0, -1]
    
        # 2. Full-step linear in Fourier space
        u_hat = np.fft.fft(u_half)
        u_hat *= np.exp(L_op * dt)
        u_linear = np.real(np.fft.ifft(u_hat))
    
        # 3. Another half-step nonlinear
        u_new = np.zeros_like(u)
        for i in range(Nx):
            sol = solve_ivp(reaction_rhs, [0, dt/2], [u_linear[i]], method='RK45', rtol=1e-6, atol=1e-8)
            u_new[i] = sol.y[0, -1]
    
        u = u_new
        U[n] = u
    
    return t, x, U


if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt
    
    # solve
    t, x, u = solve_AllenCahn(nu=1e-5)
    # plot
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    plt.contourf(x, t, u, 50)#, cmap='inferno')
    clb = plt.colorbar()
    clb.ax.tick_params(labelsize=15)
    plt.title("FD Solution", fontsize=20)
    # plt.xlabel("x", fontsize=18)
    # plt.ylabel("t", fontsize=18)
    # plt.show()
    os.makedirs('./results', exist_ok=True)
    plt.savefig(os.path.join('./results','allencahn_FD.png'), bbox_inches='tight')