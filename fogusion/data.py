import glob
import os
import random
import re

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
ARRAY_EXTS = IMG_EXTS + ("*.npy",)

def list_files(folder, exts=IMG_EXTS):
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(folder, "**", ext), recursive=True)
    return sorted(files)

def file_id(path):
    m = re.match(r"\d+", os.path.basename(path))
    if not m:
        raise SystemExit(f"pair_by = number, but no id number at the start of '{path}'")
    return int(m.group())

def read_npy(path):
    a = torch.from_numpy(np.load(path).astype(np.float32))
    if a.ndim == 2:
        return a.unsqueeze(0)
    if a.shape[-1] in (1, 3) and a.shape[0] not in (1, 3):
        return a.permute(2, 0, 1)
    return a

class PairDataset(Dataset):

    def __init__(self, degraded_files, depth_files, clean_files, size, file_format="image"):
        self.degraded_files = degraded_files
        self.depth_files = depth_files
        self.clean_files = clean_files
        self.file_format = file_format
        resize = [] if size[0] is None else [transforms.Resize(list(size))]
        self.to_tensor = transforms.Compose(resize + [transforms.ToTensor()])
        self.tensor_resize = resize[0] if resize else (lambda t: t)

    def __len__(self):
        return len(self.degraded_files)

    def _read(self, path, mode):
        if path.endswith(".npy"):
            return self.tensor_resize(read_npy(path))
        return self.to_tensor(Image.open(path).convert(mode))

    def __getitem__(self, i):
        if self.file_format == "array":
            return (self._read(self.degraded_files[i], "RGB"), self._read(self.depth_files[i], "L"),
                    self._read(self.clean_files[i], "RGB"))
        y = self.to_tensor(Image.open(self.degraded_files[i]).convert("RGB"))
        D = self.to_tensor(Image.open(self.depth_files[i]).convert("L"))
        x = self.to_tensor(Image.open(self.clean_files[i]).convert("RGB"))
        return y, D, x

def _three_lists(root, cfg):
    fmt = getattr(cfg, "file_format", "image")
    exts = ARRAY_EXTS if fmt == "array" else IMG_EXTS
    lists = []
    for key in ("degraded_dir", "depth_dir", "clean_dir"):
        folder = os.path.join(root, getattr(cfg, key))
        files = list_files(folder, exts)
        assert files, f"No files found in {folder}"
        lists.append(files)

    if getattr(cfg, "pair_by", "name") == "number":
        maps = [{file_id(f): f for f in files} for files in lists]
        common = sorted(set(maps[0]) & set(maps[1]) & set(maps[2]))
        missing = sum(len(m) for m in maps) - 3 * len(common)
        if missing:
            print(f"[WARNING] {missing} files have no partner in the other folders; they are skipped.")
        return [[m[k] for k in common] for m in maps]

    if len({len(f) for f in lists}) > 1:
        raise SystemExit(f"folder counts differ ({', '.join(str(len(f)) for f in lists)}): "
                         "foggy, depth and clear folders must hold the same images (paired by sorted name).")
    return lists

def _subset(files3, name, k, seed):
    n = len(files3[0])
    if k is None or k >= n:
        return files3
    chosen = sorted(random.Random(f"{seed}-{name}").sample(range(n), k))
    return [[f[i] for i in chosen] for f in files3]

def make_loaders(cfg, batch_size, max_test_images=None):
    size = (cfg.img_h, cfg.img_w)
    split_files = {}
    if cfg.split == "folders":
        dirs = getattr(cfg, "split_dirs", None) or {"train": "train", "val": "val", "test": "test"}
        for name in ("train", "val", "test"):
            root = os.path.join(cfg.data_root, dirs[name])
            split_files[name] = _three_lists(root, cfg) if os.path.isdir(root) else [[], [], []]
    else:
        deg, dep, cln = _three_lists(cfg.data_root, cfg)
        idx = list(range(len(deg)))
        if cfg.split == "all":
            ids = {"train": [], "val": [], "test": idx}
        elif cfg.split == "random":
            random.Random(cfg.split_seed).shuffle(idx)
            n_tr, n_va = int(0.8 * len(idx)), int(0.1 * len(idx))
            ids = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
        else:
            raise SystemExit(f"unknown split '{cfg.split}' (random | folders | all)")
        for name, chosen in ids.items():
            split_files[name] = [[deg[i] for i in chosen], [dep[i] for i in chosen],
                                 [cln[i] for i in chosen]]

    subset = getattr(cfg, "subset", None) or {}
    seed = getattr(cfg, "subset_seed", cfg.split_seed)
    loaders = {}
    for name, files3 in split_files.items():
        deg, dep, cln = _subset(files3, name, subset.get(name), seed)
        if name == "test" and max_test_images is not None:
            deg, dep, cln = deg[:max_test_images], dep[:max_test_images], cln[:max_test_images]
        ds = PairDataset(deg, dep, cln, size, getattr(cfg, "file_format", "image"))
        loaders[name] = DataLoader(ds, batch_size=batch_size,
                                   shuffle=(name == "train" and len(ds) > 0), drop_last=False)
        extra = ""
        if subset and deg:
            extra = f" (first: {', '.join(os.path.basename(f) for f in deg[:3])})"
        print(f"  split '{name}': {len(ds)} images{extra}")
    return loaders
