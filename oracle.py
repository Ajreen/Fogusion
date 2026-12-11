import argparse
import csv
import os

import numpy as np
import torch
from tqdm import tqdm

from fogusion.config import add_config_args, config_from_args
from fogusion.data import make_loaders
from fogusion.physics import get_physics

def psnr_per_image(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-12)
    return 10.0 * torch.log10(1.0 / mse)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--n_beta", type=int, default=80)
    p.add_argument("--n_light", type=int, default=26)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    cfg = config_from_args(args)
    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; choose a new --out_dir (nothing is overwritten)")
    os.makedirs(args.out_dir, exist_ok=True)

    physics = get_physics(cfg)
    betas = np.exp(np.linspace(np.log(cfg.beta_min), np.log(cfg.beta_max), args.n_beta))
    lights = np.linspace(0.5, 1.0, args.n_light)
    loader = make_loaders(cfg, batch_size=1)[args.split]

    rows = []
    for i, (y, D, x) in enumerate(tqdm(loader, desc="oracle")):
        depth = physics.depth(D.float())
        best = (-1.0, None, None)
        for b in betas:
            T = torch.exp(-float(b) * depth)
            Tc = T.clamp(cfg.t_min, 1.0)
            L = torch.tensor(lights, dtype=y.dtype).view(-1, 1, 1, 1)
            inv = ((y - L * (1.0 - Tc)) / Tc).clamp(0, 1)
            ps = psnr_per_image(inv, x.expand_as(inv))
            j = int(torch.argmax(ps))
            if float(ps[j]) > best[0]:
                best = (float(ps[j]), float(b), float(lights[j]))
        p_inv, b, l_ = best
        T = torch.exp(-b * depth)
        fit = psnr_per_image(x * T + l_ * (1.0 - T), y).item()
        rows.append((i, p_inv, fit, b, l_))

    inv = np.array([r[1] for r in rows]); fit = np.array([r[2] for r in rows])
    with open(os.path.join(args.out_dir, f"oracle_{cfg.degraded_dir}_{args.split}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "inversion_psnr", "model_fit_psnr", "beta", "light"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", f"{r[3]:.4f}", f"{r[4]:.3f}"])
    text = (f"ORACLE | {cfg.degraded_dir} | split={args.split} | n={len(rows)}\n"
            f"inversion PSNR  mean {inv.mean():.3f}  std {inv.std():.2f}\n"
            f"model-fit PSNR  mean {fit.mean():.3f}  std {fit.std():.2f}  min {fit.min():.2f}  max {fit.max():.2f}\n"
            f"grid: {args.n_beta} beta values in [{cfg.beta_min}, {cfg.beta_max}] (log), "
            f"{args.n_light} gray L in [0.5, 1]")
    with open(os.path.join(args.out_dir, f"summary_{cfg.degraded_dir}_{args.split}.txt"), "w") as fh:
        fh.write(text + "\n")
    print("\n" + text)

if __name__ == "__main__":
    main()
