import torch
import os, types, time, pandas as pd

torch.set_default_dtype(torch.float64)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class PINN(torch.nn.Module):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def __init__(self, depth:int, width:int,
            in_features=1, out_features=1, last_layer_bias=True):
        assert(depth>1 and width>1)
        super(PINN, self).__init__()
        layers = [torch.nn.Linear(in_features, width),
                  torch.nn.Tanh()]
        for _ in range(depth-1):
            layers.append(torch.nn.Linear(width, width))
            layers.append(torch.nn.Tanh())
        layers.append(torch.nn.Linear(width, out_features, bias=last_layer_bias))
        self.layers = torch.nn.Sequential(*layers).to(self.device)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        # assert(len(list(x.shape))==2 and x.shape[1]==self.layers[0].weight.shape[1])
        return self.layers(x)

    def nullify_params(self):
        [ torch.zero_(p) for _,p in self.state_dict().items() ]

    def gradients(self, y:torch.Tensor, x:torch.Tensor, order=1):
        if order == 1:
            return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                create_graph=True, only_inputs=True, )[0]
        else:
            return self.gradients(self.gradients(y,x), x, order=order-1)
        
from PDEbase import PDE
from typing import Dict, Any

def solve(pde:PDE, config:Dict[str, Any])->torch.Tensor:
    os.makedirs(f'csv/{config['group']}', exist_ok=True)
    os.makedirs(f'html/{config['group']}', exist_ok=True)

    torch.manual_seed(config['seed'])

    pde.sampled_pts(*config['N_train'])
    pde.X_domain.requires_grad = True
    pde.X_domain = pde.X_domain.to(DEVICE)
    pde.rhs = pde.rhs.to(DEVICE)
    
    model = PINN(**config['hyperparams']).to(DEVICE)
    if 'forward' in config.keys():
        local_vars = {}
        exec(config['forward'], globals(), local_vars)
        model.forward = types.MethodType(local_vars['forward'], model)
    config['summary']['params'] = torch.nn.utils.parameters_to_vector(model.parameters()).numel()

    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    model.train()

    truth = torch.tensor(config['truth']).reshape(config['shape'])
    norms = [ truth.abs().max(), truth.abs().sum(), truth.square().sum() ]
    df = pd.DataFrame(index=range(config['train_iter']),
        columns=[ 'power', 'seed', 'loss', 'time', 'RL2', 'RL1', 'RLI' ])
    df['power'] = config['power']
    df['seed'] = config['seed']

    for step in range(config['train_iter']):
        timestamp = time.time()
        optimizer.zero_grad()
        loss = pde.loss(pde, model)
        solution = model(pde.X_domain).detach().squeeze().reshape(config['shape']).cpu()
        diff = solution - truth
        loss.backward()
        optimizer.step()
        
        df.loc[step, 'loss'] = loss.item()
        df.loc[step, 'time'] = time.time() - timestamp
        df.loc[step, 'RL2'] = (diff.square().sum() / norms[2]).sqrt().item()
        df.loc[step, 'RL1'] = (diff.abs().sum() / norms[1]).item()
        df.loc[step, 'RLI'] = (diff.abs().max() / norms[0]).item()
        # print(df.iloc[step])
        row = df.loc[step]
        print(f"step={step},", ", ".join(f"{k}={row[k]}" for k in df.columns))

    df.to_csv(f'csv/{config["group"]}/{config["id"]}.csv', index=True, index_label='step')
    model.eval()
    pde.sampled_pts(*config['N_test'])
    return model(pde.X_domain.to(DEVICE)).cpu()