import argparse
import os

import numpy as np
import torch
from PIL import Image

from fogusion.data import list_files

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in_dir", required=True, help="folder of images (searched recursively)")
    p.add_argument("--out_dir", required=True, help="NEW folder for the depth PNGs")
    p.add_argument("--model", default="MiDaS",
                   choices=["MiDaS", "MiDaS_small", "DPT_Large", "DPT_Hybrid"])
    args = p.parse_args()

    files = list_files(args.in_dir)
    if not files:
        raise SystemExit(f"no images in {args.in_dir}")
    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; choose a new --out_dir (nothing is overwritten)")
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas = torch.hub.load("intel-isl/MiDaS", args.model).to(device).eval()
    tfs = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = tfs.dpt_transform if args.model.startswith("DPT") else (
        tfs.small_transform if args.model == "MiDaS_small" else tfs.default_transform)

    names = set()
    for i, path in enumerate(files):
        name = os.path.splitext(os.path.basename(path))[0] + ".png"
        if name in names:
            raise SystemExit(f"two inputs give the same output name '{name}'")
        names.add(name)
        img = np.asarray(Image.open(path).convert("RGB"))
        with torch.no_grad():
            pred = midas(transform(img).to(device))
            pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=img.shape[:2],
                                                   mode="bicubic", align_corners=False).squeeze()
        D = pred.clamp_min(0).cpu().numpy()
        D = D / max(float(D.max()), 1e-6)
        Image.fromarray((D * 255).round().astype(np.uint8)).save(os.path.join(args.out_dir, name))
        if (i + 1) % 200 == 0 or i + 1 == len(files):
            print(f"  {i + 1}/{len(files)}")
    print(f"depth maps written to {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()
