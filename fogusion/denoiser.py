import torch
import torch.nn as nn

def sigma_schedule(k, K, sigma_max, sigma_min):
    if K <= 1:
        return sigma_min
    return sigma_max * (sigma_min / sigma_max) ** (k / (K - 1))

def inflate_conv_in(unet, new_in_channels):
    old = unet.conv_in
    if old.in_channels == new_in_channels:
        return unet
    new = nn.Conv2d(new_in_channels, old.out_channels, kernel_size=old.kernel_size,
                    padding=old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old.in_channels] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    unet.conv_in = new
    unet.register_to_config(in_channels=new_in_channels)
    return unet

class Denoiser:
    def __init__(self, model, device, in_channels=None, trainable=False):
        from diffusers import DDPMScheduler, UNet2DModel
        self.unet = UNet2DModel.from_pretrained(model)
        if in_channels is not None and self.unet.conv_in.in_channels < in_channels:
            print(f"inflating conv_in {self.unet.conv_in.in_channels} -> {in_channels} channels")
            self.unet = inflate_conv_in(self.unet, in_channels)
        self.unet = self.unet.to(device)
        if trainable:
            self.unet.train()
        else:
            self.unet.eval()
            for p in self.unet.parameters():
                p.requires_grad_(False)
        self.scheduler = DDPMScheduler.from_pretrained(model)
        self.alphas_bar = self.scheduler.alphas_cumprod.to(device)

        self.eff_sigma = torch.sqrt((1.0 - self.alphas_bar) / self.alphas_bar)
        self.n_cond = self.unet.conv_in.in_channels - 3
        print(f"[Denoiser] {model} | inputs: 3 image + {self.n_cond} condition channels")

    def sigma_to_t(self, sigma):
        return max(int(torch.argmin((self.eff_sigma - float(sigma)).abs()).item()), 1)

    def __call__(self, z, sigma, cond=None):
        x0 = z.clamp(0, 1) * 2.0 - 1.0
        t = self.sigma_to_t(sigma)
        ab = self.alphas_bar[t]
        noise = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise
        inp = xt if self.n_cond == 0 else torch.cat([xt, cond * 2.0 - 1.0], dim=1)
        tt = torch.full((x0.shape[0],), t, device=x0.device, dtype=torch.long)
        eps = self.unet(inp, tt).sample
        x0_hat = (xt - (1.0 - ab).sqrt() * eps) / ab.sqrt()
        return ((x0_hat + 1.0) / 2.0).clamp(0, 1)

    def save(self, out_dir):
        try:
            self.unet.save_pretrained(out_dir)
        except Exception as e:
            print(f"  (safetensors save failed: {e}; saving as .bin)")
            self.unet.save_pretrained(out_dir, safe_serialization=False)
        self.scheduler.save_pretrained(out_dir)
