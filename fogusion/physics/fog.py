import numpy as np
import torch
import torch.nn.functional as F

def dark_channel(x, patch=7):
    m = x.min(dim=1, keepdim=True).values
    return -F.max_pool2d(-m, kernel_size=patch, stride=1, padding=patch // 2)

def estimate_light(y, top_frac=0.01):
    bright = y.mean(dim=1).flatten(1)
    k = max(1, int(top_frac * bright.shape[1]))
    L = torch.zeros(y.shape[0], 3, 1, 1, device=y.device)
    for b in range(y.shape[0]):
        idx = torch.topk(bright[b], k).indices
        L[b, :, 0, 0] = y[b].flatten(1)[:, idx].mean(dim=1)
    return L

class FogPhysics:
    name = "fog"

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def depth(D):
        d = D / D.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return 1.0 - d

    def init_theta(self, y, depth=None):
        log_beta = torch.log(torch.tensor([self.cfg.beta_init], device=y.device)
                             ).repeat(y.shape[0]).requires_grad_(True)
        L = estimate_light(y).clone().requires_grad_(True)
        return [log_beta, L]

    def free_params(self, theta):
        return theta

    def render(self, x, theta, depth):
        log_beta, L = theta
        T = torch.exp(-log_beta.exp().view(-1, 1, 1, 1) * depth)
        return x * T + L.clamp(0, 1) * (1.0 - T)

    @staticmethod
    def init_z(y):
        return torch.clone(y)

    def clip_theta(self, theta):
        with torch.no_grad():
            theta[0].clamp_(np.log(self.cfg.beta_min), np.log(self.cfg.beta_max))

    @staticmethod
    def beta(theta):
        return theta[0].detach().exp()

    def x_step(self, y, depth, theta):
        log_beta, L = theta
        with torch.no_grad():
            beta = log_beta.exp().view(-1, 1, 1, 1)
            T = torch.exp(-beta * depth).clamp(self.cfg.t_min, 1.0)
            x = ((y - L.clamp(0, 1) * (1.0 - T)) / T).clamp(0, 1)
        return x, T

    def theta_loss(self, y, depth, z, theta):
        log_beta, L = theta
        beta = log_beta.exp().view(-1, 1, 1, 1)
        T = torch.exp(-beta * depth)
        Lc = L.clamp(0, 1)
        y_hat = z * T + Lc * (1.0 - T)
        x_raw = (y - Lc * (1.0 - T)) / T.clamp(self.cfg.t_min, 1.0)
        return (torch.mean((y - y_hat) ** 2)
                + self.cfg.w_dc * torch.mean(dark_channel(x_raw).clamp_min(0))
                + self.cfg.w_neg * torch.mean(torch.relu(-x_raw) ** 2))

    @staticmethod
    def condition(T, depth, y, n_channels):
        if n_channels == 0:
            return None
        if n_channels == 2:
            return torch.cat([T[:, :1], depth], dim=1)
        if n_channels == 5:
            return torch.cat([T[:, :1], depth, y], dim=1)
        raise ValueError(f"no conditioning with {n_channels} channels")
