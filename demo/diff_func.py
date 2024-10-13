"Differentiable Functions"

import random
import numpy as np
import torch

# constant
torch.pi = torch.acos(torch.tensor(-1.))

def rosenbrock(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def rosenbrock_grad(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return torch.cat([-(1 - x) * 2 - 100 * (y - x ** 2) * 4 * x,
                      100 * (y - x ** 2) * 2])

def himmelblau(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return (x**2 + y - 11) ** 2 + (x + y**2 -7) ** 2

def himmelblau_grad(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return torch.cat([(x**2 + y - 11) * 4 * x + (x + y**2 -7) * 2,
                      (x**2 + y - 11) * 2 + (x + y**2 -7) * 4 * y])

def rastrigin(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    A = 10
    f = (
        A * 2
        + (x ** 2 - A * lib.cos(x * lib.pi * 2))
        + (y ** 2 - A * lib.cos(y * lib.pi * 2))
    )
    return f

def rastrigin_grad(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    A = 10
    df = [
        (x * 2 + A * lib.sin(x * lib.pi * 2) * lib.pi * 2),
        (y * 2 + A * lib.sin(y * lib.pi * 2) * lib.pi * 2)
    ]
    return torch.cat(df)

def holdertable(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return - lib.abs( lib.sin(x) * lib.cos(y) ) * lib.exp( lib.abs( 1- lib.sqrt(x ** 2 + y ** 2)/ lib.pi ) )

def holdertable_grad(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    f_x = - lib.sign( lib.sin(x) ) * lib.abs( lib.cos(y) ) * lib.exp( lib.abs( 1- lib.sqrt(x ** 2 + y ** 2)/ lib.pi ) ) * \
          ( lib.cos(x) - lib.sin(x) * lib.sign( 1- lib.sqrt(x ** 2 + y ** 2)/ lib.pi ) /lib.sqrt(x ** 2 + y ** 2) * x /lib.pi )
    f_y = - lib.abs( lib.sin(x) ) * lib.sign( lib.cos(y) ) * lib.exp( lib.abs( 1- lib.sqrt(x ** 2 + y ** 2)/ lib.pi ) ) * \
          ( -lib.sin(y) - lib.cos(y) * lib.sign( 1- lib.sqrt(x ** 2 + y ** 2)/ lib.pi ) /lib.sqrt(x ** 2 + y ** 2) * x /lib.pi )
    return torch.cat([f_x, f_y])

def schaffer(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    return .5 + (lib.sin(x ** 2 - y **2) ** 2 - 0.5) / (1 + 0.001 * (x ** 2 + y **2)) ** 2

def schaffer_grad(tensor, lib=torch):
    # https://en.wikipedia.org/wiki/Test_functions_for_optimization
    if type(tensor) is list:
        x, y = tensor
    else:
        x, y = lib.split(tensor, (1, 1))
    f_x = (lib.sin(2*(x ** 2 - y **2)) * 2 * x) / (1 + 0.001 * (x ** 2 + y **2)) ** 2 \
          -2 * (lib.sin(x ** 2 - y **2) ** 2 - 0.5) / (1 + 0.001 * (x ** 2 + y **2)) ** 3 * 0.002 * x
    f_y = (-lib.sin(2*(x ** 2 - y **2)) * 2 * y) / (1 + 0.001 * (x ** 2 + y **2)) ** 2 \
          -2 * (lib.sin(x ** 2 - y **2) ** 2 - 0.5) / (1 + 0.001 * (x ** 2 + y **2)) ** 3 * 0.002 * y
    return torch.cat([f_x, f_y])


if __name__ == '__main__':
    # set random seed
    seed=2024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    fun_names = ['rosenbrock', 'himmelblau', 'rastrigin', 'holdertable', 'schaffer']
    for i, f_name in enumerate(fun_names):
        print('Testing '+f_name+' function...')
        fun = eval(fun_names[i])
        grad = eval(fun_names[i]+'_grad')
        
        # random point
        z = torch.randn(2)
        f, g = fun(z), grad(z)
        v = torch.randn(2)
        h = 1e-5
        df = (fun(z + h*v) - f)/h
        gv = torch.inner(g, v)
        relerr = torch.abs(df - gv)/torch.linalg.norm(g)
        print('The error between gradient and finite-difference approximation is: {}\n'.format(relerr.item()))