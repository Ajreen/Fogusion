import torch

from .denoiser import sigma_schedule

def theta_step(physics, y, depth, z, theta, opt, steps, clip):
    if opt is None:
        return
    z = z.detach()
    for _ in range(steps):
        loss = physics.theta_loss(y, depth, z, theta)
        opt.zero_grad(); loss.backward(); opt.step()
        if clip:
            physics.clip_theta(theta)

def _start(physics, y, D, cfg):
    depth = physics.depth(D)
    theta = physics.init_theta(y, depth)
    free = physics.free_params(theta)
    opt = torch.optim.Adam(free, lr=cfg.theta_lr) if free else None
    return depth, theta, opt, physics.init_z(y)

def run_loop(y, D, physics, denoiser, cfg, sigma_max=None, sigma_min=None):
    smax = cfg.sigma_max if sigma_max is None else sigma_max
    smin = cfg.sigma_min if sigma_min is None else sigma_min
    n_cond = 0 if denoiser is None else denoiser.n_cond
    depth, theta, opt, z = _start(physics, y, D, cfg)
    for k in range(cfg.K):
        x, T = physics.x_step(y, depth, theta)
        with torch.no_grad():
            u = z - cfg.eta * (z - x)
            if denoiser is None:
                z = u.clamp(0, 1)
            else:
                cond = physics.condition(T, depth, y, n_cond)
                z = denoiser(u, sigma_schedule(k, cfg.K, smax, smin), cond)
        theta_step(physics, y, depth, z, theta, opt, cfg.theta_steps, clip=True)
    return z.detach().clamp(0, 1), physics.beta(theta)
