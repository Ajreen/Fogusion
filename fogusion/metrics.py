import numpy as np
import torch

def psnr_list(a, b):
    out = []
    for i in range(a.shape[0]):
        mse = torch.mean((a[i] - b[i]) ** 2).item()
        out.append(10.0 * np.log10(1.0 / max(mse, 1e-12)))
    return out

def ssim_list(a, b):
    from skimage.metrics import structural_similarity as ssim
    out = []
    for i in range(a.shape[0]):
        x = a[i].permute(1, 2, 0).detach().cpu().numpy()
        z = b[i].permute(1, 2, 0).detach().cpu().numpy()
        out.append(ssim(x, z, channel_axis=2, data_range=1.0))
    return out

class LPIPSMetric:

    def __init__(self, device):
        try:
            import lpips
            self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as e:
            print(f"[LPIPS] unavailable ({e.__class__.__name__}): pip install lpips")
            self.fn = None

    @torch.no_grad()
    def __call__(self, a, b):
        if self.fn is None:
            return [float("nan")] * a.shape[0]
        return self.fn(a * 2 - 1, b * 2 - 1).flatten().tolist()

def paired_stats(a, b, n_boot=10000, seed=110):
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    t_p = stats.ttest_rel(a, b).pvalue
    try:
        w_p = stats.wilcoxon(d).pvalue
    except ValueError:
        w_p = float("nan")
    return d.mean(), lo, hi, t_p, w_p, int((d > 0).sum()), d.size
