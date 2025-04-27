import torch, wandb.wandb_run


torch.set_default_dtype(torch.float64)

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

    def forward(self, x) -> torch.Tensor:
        # assert(len(list(x.shape))==2 and x.shape[1]==self.layers[0].weight.shape[1])
        return self.layers(x)

    def nullify_params(self):
        [ torch.zero_(p) for _,p in self.state_dict().items() ]

    def gradients(self, y, x, order=1):
        if order == 1:
            return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                create_graph=True, only_inputs=True, )[0]
        else:
            return self.gradients(self.gradients(y,x), x, order=order-1)

from PDEbase import PDE

def solve(pde:PDE, run:wandb.wandb_run.Run)->torch.Tensor:
    run.define_metric('loss', summary='min')
    run.define_metric('RL2', summary='min')
    run.define_metric('MAE', summary='min')
    run.define_metric('MSE', summary='min')
    run.define_metric('MAX', summary='min')
    torch.manual_seed(run.config.seed)

    pde.sampled_pts(*run.config.N_train)
    pde.X_domain.requires_grad = True
    
    model = PINN(**run.config.hyperparams)
    run.summary['params'] = torch.nn.utils.parameters_to_vector(model.parameters()).numel()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=run.config.lr)
    model.train()

    truth = torch.tensor(run.config.truth).reshape(run.config.shape)

    for _ in range(run.config.train_iter):
        optimizer.zero_grad()
        loss = pde.loss(pde, model)
        solution = model(pde.X_domain).detach().squeeze().reshape(run.config.shape)
        diff = solution - truth
        run.log({
            "loss": loss.item(),
            "solution": wandb.Image(solution.unsqueeze(-1).numpy()),
            "error": wandb.Image(diff.unsqueeze(-1).numpy()),
            'RL2': (diff.square().sum() / truth.square().sum()).sqrt(),
            'MAE': diff.abs().mean(),
            'MSE': diff.square().mean(),
            'MAX': diff.abs().max(),
        }, step=_)
        loss.backward()
        optimizer.step()

    model.eval()
    pde.sampled_pts(*run.config.N_test)
    return model(pde.X_domain)