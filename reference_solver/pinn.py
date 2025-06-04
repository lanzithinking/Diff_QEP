import torch, wandb.wandb_run
import os, types, time, pandas as pd
import plotly.graph_objects as go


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

def solve(pde:PDE, run:wandb.wandb_run.Run)->torch.Tensor:
    os.makedirs(f'csv/{run.group}', exist_ok=True)
    os.makedirs(f'html/{run.group}', exist_ok=True)

    run.define_metric('loss', summary='min')
    run.define_metric('RL2', summary='min')
    run.define_metric('RL1', summary='min')
    run.define_metric('RLI', summary='min')
    torch.manual_seed(run.config.seed)

    pde.sampled_pts(*run.config.N_train)
    pde.X_domain.requires_grad = True
    pde.X_domain = pde.X_domain.to(DEVICE)
    pde.rhs = pde.rhs.to(DEVICE)
    
    model = PINN(**run.config.hyperparams).to(DEVICE)
    if 'forward' in run.config:
        local_vars = {}
        exec(run.config.forward, globals(), local_vars)
        model.forward = types.MethodType(local_vars['forward'], model)
    run.summary['params'] = torch.nn.utils.parameters_to_vector(model.parameters()).numel()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=run.config.lr)
    model.train()

    truth = torch.tensor(run.config.truth).reshape(run.config.shape)
    norms = [ truth.abs().max(), truth.abs().sum(), truth.square().sum() ]
    df = pd.DataFrame(index=range(run.config.train_iter),
        columns=[ 'power', 'seed', 'loss', 'time', 'RL2', 'RL1', 'RLI' ])
    df['power'] = run.config.power
    df['seed'] = run.config.seed

    for step in range(run.config.train_iter):
        timestamp = time.time()
        optimizer.zero_grad()
        loss = pde.loss(pde, model)
        solution = model(pde.X_domain).detach().squeeze().reshape(run.config.shape).cpu()
        diff = solution - truth
        loss.backward()
        optimizer.step()
        df.loc[step, 'loss'] = loss.item()
        df.loc[step, 'time'] = time.time() - timestamp
        df.loc[step, 'RL2'] = (diff.square().sum() / norms[2]).sqrt().item()
        df.loc[step, 'RL1'] = (diff.abs().sum() / norms[1]).item()
        df.loc[step, 'RLI'] = (diff.abs().max() / norms[0]).item()
        df.iloc[:step+1].to_csv(f'csv/{run.group}/{run.id}.csv', index=True, index_label='step')
        run.log({
            "loss": df.loc[step, 'loss'],
            "solution": wandb.Image(solution.unsqueeze(-1).numpy()),
            "error": wandb.Image(diff.unsqueeze(-1).numpy()),
            'RL2': df.loc[step, 'RL2'],
            'RL1': df.loc[step, 'RL1'],
            'RLI': df.loc[step, 'RLI'],
        }, step=step)
        if hasattr(run.config, 'save_freq') and step % run.config.save_freq == 0:
            go.Figure(data=[
                go.Surface(
                    x=pde.X_domain[:,0].detach().reshape(run.config.shape).cpu(),
                    y=pde.X_domain[:,1].detach().reshape(run.config.shape).cpu(),
                    z=solution,
                    opacity=0.5, name='solution'),
                go.Scatter3d(
                    x=pde.X_domain[:,0].detach().cpu(),
                    y=pde.X_domain[:,1].detach().cpu(),
                    z=diff.flatten(),
                    mode='markers', name='diff'),
            ]).write_html(f'html/{run.group}/{run.id}.html',
                           include_plotlyjs='cdn', full_html=False,
                           div_id=f'{run.name}-{step}')

    model.eval()
    pde.sampled_pts(*run.config.N_test)
    return model(pde.X_domain.to(DEVICE)).cpu()