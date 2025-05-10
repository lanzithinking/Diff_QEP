import os, sys, torch, types, pandas as pd
sys.path.insert(0, 'src')

from PDEbase import PDE
from pinn import PINN
from darcy_FEM import solution as darcy_FEM_solver
from darcy_FEM import a_fn
import plotly.graph_objects as go

class Darcy(PDE):
    """
    -div(exp(a(x,y)) * u(x,y)) = f(x,y), (x, y) in [0,1]x[0,1]
    u(x, y) = g(x,y), (x, y) in {0,1}x[0,1] U [0,1]x{0,1}
    """
    mse = torch.nn.MSELoss(reduction='mean')

    def __init__(self, gamma, bdy_g, rhs_f, domain):
        self.gamma = gamma  # noise level
        self.vars = [ 'x', 'y' ]
        self.bdy_g = bdy_g
        self.rhs_f = rhs_f
        self.domain = domain
        # a(x,y) is written in darcy_FEM.py

    def observe(self, m, n):
        index = torch.ones(self.X_domain.shape[0]).multinomial(n,
                    generator=torch.Generator().manual_seed(2025))
        self.obs_p = self.X_domain[index]
        obs_u = darcy_FEM_solver(m, query_pts=self.obs_p)
        self.obs_u = obs_u + self.gamma * torch.randn(*obs_u.shape)

    def loss(self, model:PINN, step=0):
        u, a = model(self.X_domain).T
        divergence = model.gradients((torch.exp(a)*u).sum(), self.X_domain).sum(dim=1)
        residual = self.mse(-divergence, self.rhs)
        regression = self.mse(self.obs_u, model(self.obs_p)[:, 0])
        return regression * 10 + residual


def forward(self, x:torch.Tensor) -> torch.Tensor:
    nn_out = self.layers(x)
    dist_bdy = torch.min(x[:, 0] * (1 - x[:, 0]), x[:, 1] * (1 - x[:, 1]))
    nn_out[:, 0] *= dist_bdy # hard constraint https://doi.org/10.1137/21M1397908
    return nn_out

darcy = Darcy(
    gamma = 1e-3,
    bdy_g = lambda x: torch.zeros(x.shape[0]),
    rhs_f = lambda x: torch.ones(x.shape[0]),
    domain = torch.tensor([[0, 1], [0, 1]]),
)


def solve(seed)->torch.Tensor:
    os.makedirs(f'csv/Darcy', exist_ok=True)
    os.makedirs(f'html/Darcy', exist_ok=True)

    torch.manual_seed(seed)

    darcy.sampled_pts(625, 100)
    darcy.observe(80, 200)

    model = PINN(depth = 5, width =200, in_features= 2, out_features= 2)
    model.forward = types.MethodType(forward, model)
    darcy.X_domain.requires_grad = True

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    a_truth = a_fn(darcy.X_domain).detach()
    u_truth = darcy_FEM_solver(80, query_pts=darcy.X_domain.detach())
    norms = [ a_truth.abs().max(), a_truth.abs().sum(), a_truth.square().sum(),
              u_truth.abs().max(), u_truth.abs().sum(), u_truth.square().sum() ]
    df = pd.DataFrame(index=range(5001),
        columns=[ 'seed', 'loss', 'RL2a', 'RL1a', 'RLIa', 'RL2u', 'RL1u', 'RLIu' ])
    df['seed'] = seed

    for step in df.index:
        optimizer.zero_grad()
        loss = darcy.loss(model, step)
        u_guess, a_guess = model(darcy.X_domain).detach().T
        diff = a_guess - a_truth
        df.loc[step, 'loss'] = loss.item()
        df.loc[step, 'RL2a'] = (diff.square().sum() / norms[2]).sqrt().item()
        df.loc[step, 'RL1a'] = (diff.abs().sum() / norms[1]).item()
        df.loc[step, 'RLIa'] = (diff.abs().max() / norms[0]).item()
        diff = u_guess - u_truth
        df.loc[step, 'RL2u'] = (diff.square().sum() / norms[5]).sqrt().item()
        df.loc[step, 'RL1u'] = (diff.abs().sum() / norms[4]).item()
        df.loc[step, 'RLIu'] = (diff.abs().max() / norms[3]).item()
        df.iloc[:step+1].to_csv(f'csv/Darcy/{seed}.csv', index=True, index_label='step')
        loss.backward()
        optimizer.step()

    model.eval()
    u_predict, a_predict = model(darcy.X_domain).T.detach()
    go.Figure(data=[
        go.Surface(
            x=darcy.X_domain[:,0].detach().reshape(24, 24),
            y=darcy.X_domain[:,1].detach().reshape(24, 24),
            z=u_predict.reshape(24, 24),
            opacity=0.5, name='u_predict'),
        go.Scatter3d(
            x=darcy.X_domain[:,0].detach(),
            y=darcy.X_domain[:,1].detach(),
            z=a_predict,
            mode='markers',
            marker=dict(size=2, color='blue'),
            name='a_predict'),
        go.Scatter3d(
            x=darcy.obs_p[:,0].detach(),
            y=darcy.obs_p[:,1].detach(),
            z=darcy.obs_u.flatten(),
            mode='markers',
            marker=dict(size=2, color='red'),
            name='observation'),
    ],  layout=dict(legend=dict(x=0, y=1, xanchor='left', yanchor='top')))\
        .write_html(f'html/Darcy/D-0-{seed}.html', include_plotlyjs='cdn',
                    full_html=False, div_id=f'D-0-{seed}-{len(df.index)}')

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("Solve Inverse Darcy Flow with PINN")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()
    solve(args.seed)