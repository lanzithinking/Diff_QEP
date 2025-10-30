import torch
import sys, re, inspect
sys.path.insert(0, 'util')
from sample_points import sampled_pts_grid
# from linear_operator.operators import DiagLinearOperator
from typing import Tuple, List

class PDE(object):
    """ PDE base class """
    num_u_diff : int = 0
    vars : list = None
    domain : torch.Tensor = None
    rhs_f : callable = None
    bdy_g : callable = None
    rhs : torch.Tensor = None
    bdy : torch.Tensor = None
    time_dependent = False

    def __init__(self):
        pass

    def to_dict(self):
        config = {
            'name': self.__class__.__name__,
            **{k: v for k, v in self.__dict__.items() if not callable(v)}
        }

        for fn_key in ['bdy_g', 'rhs_f']:
            if hasattr(self, fn_key):
                try:
                    src = inspect.getsource(getattr(self, fn_key))
                    src = src.split('=', 1)[1].strip().replace('\\\n', '')
                    config[fn_key] = re.sub(r'\s+', ' ', src)
                except (TypeError, OSError):
                    pass
        return config

    def sampled_pts(self, N_domain, N_boundary, sampled_type='grid'):
        Xd, Xb = sampled_pts_grid(N_domain, N_boundary, self.domain, time_dependent=self.time_dependent)
        if sampled_type == 'random':
            Xd += torch.randn(*Xd.shape) * 1e-2
        elif sampled_type == 'grid':
            pass
        else:
            raise ValueError('sampled_type should be grid or random')
        self.X_domain = Xd
        self.X_boundary = Xb
        self.X_db = torch.cat([self.X_domain, self.X_boundary])
        self.rhs = self.rhs_f(self.X_domain)
        self.bdy = self.bdy_g(self.X_boundary)

    def loss(self, mu, power=2.0):
        lhs = self.lhs(mu)
        e = lhs - torch.cat([self.rhs, self.bdy], -1)  # PDE residual in domain and boundary
        r = e.pow(2).sum(-1)
        res = r.pow(power/2) / 2
        res += .5*(1-power/2) * (self.X_db.shape[0]) * r.log()
        return res.mean(-1), e[..., :self.X_domain.shape[0]]

    def lhs(self, u):
        raise NotImplementedError("lhs function not implemented in PDE base class")

    def d_lhs(self, u):
        """ Jacobian of the left-hand side """
        u.requires_grad = True
        return torch.autograd.functional.jacobian(self.lhs, u)

    def extract_solution(self, mu:torch.Tensor, var=None) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        raise NotImplementedError("extract_solution function not implemented in PDE base class")

    def propagate_distribution(self, mu, covar, u0=None, linrz=None, interleaved=True, eps=1e-6, diag=True):
        """ Propagate the distribution through the PDE """
        if u0 is None: u0 = mu
        if linrz is None: linrz = self.lhs(u0), self.d_lhs(u0)
        fun, jac = linrz
        mu_ = fun + (jac * (mu - u0)).sum(dim=tuple(range(-mu.ndim, 0)))
        if not interleaved: jac = jac.permute((0,) + tuple(range(-1, -jac.ndim, -1)))
        jac = jac.reshape(jac.shape[0], -1)
        if not diag:
            covar_ = jac.matmul(covar).matmul(jac.transpose(-1, -2)) + eps * torch.eye(jac.shape[0], device=covar.device)
        else:
            var_ = (jac.matmul(covar) * jac).sum(-1) + eps
            covar_ = DiagLinearOperator(var_)
        return mu_, covar_