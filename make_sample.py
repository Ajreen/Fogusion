import argparse
import os
import shutil

from fogusion.config import add_config_args, config_from_args
from fogusion.data import make_loaders

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--n", type=int, default=5, help="number of test images to copy")
    p.add_argument("--out", default="data/sample")
    args = p.parse_args()
    cfg = config_from_args(args)
    ds = make_loaders(cfg, batch_size=1)["test"].dataset
    triples = list(zip(ds.degraded_files, ds.depth_files, ds.clean_files))[:args.n]
    folders = (cfg.degraded_dir, cfg.depth_dir, cfg.clean_dir)
    for f in folders:
        os.makedirs(os.path.join(args.out, f), exist_ok=True)
    for tri in triples:
        for src, f in zip(tri, folders):
            dst = os.path.join(args.out, f, os.path.basename(src))
            if os.path.exists(dst):
                raise SystemExit(f"{dst} already exists; choose a new --out")
            shutil.copy2(src, dst)
    print(f"copied {len(triples)} test images to {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
