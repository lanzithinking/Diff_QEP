import torch
import sys, re, inspect
sys.path.insert(0, 'util')
from sample_points import sampled_pts_grid


class PDE(object):
    """ PDE base class """
    vars = None
    domain = None
    rhs_f = None
    bdy_g = None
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

    def loss(self, mu, var=None, power=2.0):
        lhs_u, lhs_v = self.lhs(mu, var)
        e_u = lhs_u - torch.cat([self.rhs, self.bdy], -1)  # PDE residual
        r = (e_u.pow(2)/lhs_v).sum(-1)
        res = r.pow(power/2) / 2
        res += .5*(1-power/2) * (self.X_db.shape[0]) * r.log()
        return res.mean(-1), e_u[..., :self.X_domain.shape[0]]

    def lhs(self, mu, var=None):
        raise NotImplementedError("lhs function not implemented in PDE base class")

    def extract_solution(self, mu, var=None):
        raise NotImplementedError("extract_solution function not implemented in PDE base class")