import argparse
import csv
import os

import numpy as np
import torch
from tqdm import tqdm

from fogusion.config import add_config_args, config_from_args
from fogusion.data import make_loaders
from fogusion.denoiser import Denoiser
from fogusion.metrics import LPIPSMetric, paired_stats, psnr_list
from fogusion.physics import get_physics
from fogusion.solver import run_loop

def parse_method(spec, cfg):
    if "=" not in spec:
        raise SystemExit(f"--method expects NAME=MODEL, got '{spec}'")
    name, rest = spec.split("=", 1)
    parts = rest.rsplit(":", 2)
    if len(parts) == 3:
        try:
            return name, parts[0], float(parts[1]), float(parts[2])
        except ValueError:
            pass
    return name, rest, cfg.sigma_max, cfg.sigma_min

def split_settings(spec):
    parts = spec.split("|")
    return parts[0], [x for x in parts[1:] if x.strip()]

def save_png(t, path):
    from PIL import Image
    a = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    Image.fromarray(a).save(path)

def run_fogusion(loader, physics, model, smax, smin, cfg, device):
    den = None if model == "physics" else Denoiser(model, device)
    torch.manual_seed(cfg.seed)
    outs, betas = [], []
    for y, D, _ in tqdm(loader, desc=os.path.basename(str(model).rstrip("/\\"))):
        y, D = y.to(device), D.to(device).float()
        z, beta = run_loop(y, D, physics, den, cfg, smax, smin)
        outs.append(z.cpu()); betas += beta.cpu().flatten().tolist()
    return torch.cat(outs), betas

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--method", action="append", default=[], help="NAME=MODEL[:SMAX:SMIN], repeatable")
    p.add_argument("--reference", default=None, help="method for the paired tests (default: first)")
    p.add_argument("--save_images", type=int, default=0, help="save outputs of the first N images")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    cfg = config_from_args(args)
    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; choose a new --out_dir (nothing is overwritten)")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{cfg.degraded_dir}_{args.split}"
    print(f"=== EVALUATION | {cfg.degraded_dir} | split={args.split} | device={device} ===")

    def loader(batch_size):
        return make_loaders(cfg, batch_size=batch_size)[args.split]

    refs = [(y, x) for y, _, x in loader(2)]
    Y = torch.cat([y for y, _ in refs]).clamp(0, 1)
    Xgt = torch.cat([x for _, x in refs])
    lpips_fn = LPIPSMetric(device)

    def metrics(Z):
        P, L = [], []
        for i in range(0, Z.shape[0], 8):
            z, x = Z[i:i + 8].to(device), Xgt[i:i + 8].to(device)
            P += psnr_list(z, x); L += lpips_fn(z, x)
        return P, L

    results, betas = {"input": (*metrics(Y), Y)}, {}
    for spec in args.method:
        spec, changes = split_settings(spec)
        mcfg = config_from_args(argparse.Namespace(config=args.config, set=list(args.set) + changes,
                                                   data_root=args.data_root, degraded_dir=args.degraded_dir))
        name, model, smax, smin = parse_method(spec, mcfg)
        if changes:
            print(f"[{name}] own settings: {', '.join(changes)}")
        Z, betas[name] = run_fogusion(loader(2), get_physics(mcfg), model, smax, smin, mcfg, device)
        results[name] = (*metrics(Z), Z)

    names = [n for n in results if n != "input"]
    ref = args.reference or (names[0] if names else "input")

    with open(os.path.join(args.out_dir, f"per_image_{tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image"] + [f"{n}_{m}" for n in results for m in ("psnr", "lpips")]
                   + [f"{n}_beta" for n in betas])
        for i in range(len(results["input"][0])):
            row = [i]
            for n in results:
                P, L, _ = results[n]
                row += [f"{P[i]:.3f}", f"{L[i]:.4f}"]
            row += [f"{betas[n][i]:.4f}" for n in betas]
            w.writerow(row)

    lines = [f"EVALUATION | {cfg.degraded_dir} | split={args.split} | n={len(results['input'][0])} | reference={ref}", "",
             f"{'method':28s} {'PSNR':>14s} {'LPIPS':>8s} {'mean beta':>10s}"]
    for n in results:
        P, L, _ = results[n]
        b = f"{np.mean(betas[n]):10.3f}" if n in betas else ""
        lines.append(f"{n:28s} {np.mean(P):7.3f}+/-{np.std(P):5.2f} {np.nanmean(L):8.4f} {b}")
    for label, j, flip, fmt in [("PSNR", 0, False, "8.3f"), ("LPIPS (positive = method better)", 1, True, "8.4f")]:
        lines += ["", f"Paired {label} differences vs {ref}:",
                  f"{'method':28s} {'mean':>8s} {'95% CI':>18s} {'t-test p':>10s} {'Wilcoxon p':>11s} {'improved':>9s}"]
        for n in names:
            if n == ref:
                continue
            a, b = (results[ref][j], results[n][j]) if flip else (results[n][j], results[ref][j])
            m, lo, hi, tp, wp, k, N = paired_stats(a, b)
            lines.append(f"{n:28s} {m:{fmt}} [{lo:{fmt[1:]}},{hi:{fmt[1:]}}] {tp:10.2e} {wp:11.2e} {k:4d}/{N}")
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, f"summary_{tag}.txt"), "w") as fh:
        fh.write(text + "\n\nsettings: " + " | ".join(f"{k}={v}" for k, v in vars(cfg).items()) + "\n")
    print("\n" + text + f"\n\nsaved to {os.path.abspath(args.out_dir)}")

    if args.save_images > 0:
        for n in ["gt"] + list(results):
            os.makedirs(os.path.join(args.out_dir, "images", n), exist_ok=True)
        for i in range(min(args.save_images, Y.shape[0])):
            save_png(Xgt[i], os.path.join(args.out_dir, "images", "gt", f"{i:03d}.png"))
            for n in results:
                save_png(results[n][2][i], os.path.join(args.out_dir, "images", n, f"{i:03d}.png"))

if __name__ == "__main__":
    main()
