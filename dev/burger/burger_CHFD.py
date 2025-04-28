import numpy as np

def u_truth(t, x, nu=0.02):
    """ t,x must be grid points on [0,1]x[-1,1] and have the same shape """
    [Gauss_pts, weights] = np.polynomial.hermite.hermgauss(80)
    temp = x - np.sqrt(4 * nu * t) * Gauss_pts
    val1 = weights * np.sin(np.pi * temp) * np.exp(-np.cos(np.pi * temp) / (2 * np.pi * nu))
    val2 = weights * np.exp(-np.cos(np.pi * temp) / (2 * np.pi * nu))
    return - val1.sum(axis=1) / val2.sum(axis=1)

def solve_Burgers(n, nu=0.02):
    """ Cole-Hopf transformation to solve the Burgers' equation. """
    """ u_t +  u u_x - \nu u_xx = 0, (t, x) in [0,1]x[-1,1], \nu = 0.02 """
    """ u(0, x) = -sin(pi x), x in (-1,1) """
    """ u(t, -1) = u(t, 1) = 0, t in [0,1] """
    t = np.linspace(0, 1, n+2)
    x = np.linspace(-1, 1, n+2)
    tt, xx = np.meshgrid(t, x)
    tx = np.vstack([tt.flatten(), xx.flatten()])
    u = u_truth(tx[0].reshape(-1, 1), tx[1].reshape(-1, 1), nu)
    return np.stack([tt, xx, u.reshape(n+2, n+2)])


if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt
    txu = solve_Burgers(24, .1)
    txu = txu[:, 1:-1, 1:]
    t=txu[0]; x=txu[1]; z=txu[2]
    plt.figure(figsize=(6,5))
    plt.tick_params(axis='both', which='major', labelsize=15)
    plt.contourf(x, t, z)#, 50)#, cmap='inferno')
    clb = plt.colorbar()
    clb.ax.tick_params(labelsize=15)
    plt.title("FD Solution", fontsize=20)
    # plt.xlabel("x", fontsize=18)
    # plt.ylabel("t", fontsize=18)
    # plt.show()
    os.makedirs('./results', exist_ok=True)
    plt.savefig(os.path.join('./results','burger_FD.png'), bbox_inches='tight')