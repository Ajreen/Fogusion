# Fogusion: Fusing Physics and Diffusion Priors to See Through Fog

Testing code for the paper *Fogusion: Fusing Physics and Diffusion Priors to See Through Fog*.

Fogusion is an unrolled defogging solver. Each of its K = 10 stages has three steps:

| Step | What it does | Learned? |
|---|---|---|
| X-step | undoes the fog with the scattering model, `x = (y − L(1 − T)) / max(T, 0.1)`, `T = exp(−β·d)`, clipped to [0, 1] | no |
| Z-step | one denoising step of a diffusion UNet, conditioned on `[T, d, y]` | yes |
| θ-step | refits the fog density β and airlight L of the image (data term + dark channel + no negative pixels) | no |

## Results (fog benchmark derived from Foggy Cityscapes, 50 test images, PSNR in dB)

| Method | Training data | Medium fog | Dense fog (unseen) |
|---|---|---|---|
| Foggy input | – | 22.58 | 15.26 |
| Ours, physics only | none | 25.37 | 17.90 |
| Ours, fog-aware denoiser | clear images only | 26.21 | 18.56 |
| **Ours, end-to-end** | 400 pairs | **34.34** | **22.96** |

## Install

```
pip install -r requirements.txt
```
LPIPS downloads AlexNet weights once.
`make_depth.py` downloads MiDaS through `torch.hub` once.

## Data

**Fog benchmark.** 500 street scenes derived from Foggy Cityscapes (C. Sakaridis, D. Dai, L. Van Gool,
"Semantic Foggy Scene Understanding with Synthetic Data", IJCV 2018), each with a clear image, fog at a
medium and a dense level, and a MiDaS depth map. The Cityscapes licence does not allow the images to be
redistributed, so they are not in this repository. Get Foggy Cityscapes from the Cityscapes website and put
the files here (foggy, depth and clear images are paired by sorted file name, so the three folders must
hold the same scenes):
```
data/Foggy_Cityscapes2/   Medium_Fog/  Dense_Fog/  No_Fog/  MiDaS_depth/
```
If you only have the foggy and clear images, make the depth maps with
`python make_depth.py --in_dir data/Foggy_Cityscapes2/No_Fog --out_dir data/Foggy_Cityscapes2/MiDaS_depth`.

**RESIDE-6K** (Table 4). Put the official test set here and make its depth maps:
```
data/RESIDE-6K/test/hazy  test/GT
python make_depth.py --in_dir data/RESIDE-6K/test/hazy --out_dir data/RESIDE-6K/test/depth
```
All RESIDE settings are in `configs/reside.json` (β0 = 0.5, official split, 128 × 256).

## Checkpoints

```
models/finetuned_ddpm_e2e_clean/        Fogusion, end-to-end (34.34 dB)
models/finetuned_ddpm_fogaware_clean/   Fogusion without pairs (fog-aware denoiser)
```
Checkpoints: available from the authors on request.

## Quick test on 5 images

`make_sample.py` copies the first 5 images of the fixed test split into `data/sample/` from your own copy
of the data (it is not committed to the repository: see the licence note above). With a checkpoint in `models/`:
```
python make_sample.py --n 5
python evaluate.py --data_root data/sample --set split=all --method fogusion=models/finetuned_ddpm_e2e_clean --save_images 5 --out_dir results/sample
```
The restored images are saved in `results/sample/images/`. PSNR on 5 images differs from the 50-image average in the paper.

## Test on the full test set

```
python evaluate.py --method physics=physics --method fogusion=models/finetuned_ddpm_e2e_clean --out_dir results/medium_test
python evaluate.py --degraded_dir Dense_Fog --method physics=physics --method fogusion=models/finetuned_ddpm_e2e_clean --out_dir results/dense_test
```
The pairs-free model uses a lower noise schedule: `--method pairsfree=models/finetuned_ddpm_fogaware_clean:0.15:0.02`.
RESIDE-6K: add `--config configs/reside.json` to the same commands, with your RESIDE checkpoints.
`evaluate.py` reports PSNR and LPIPS per image and paired tests against the first method.

## Oracle (how far the data are from the two-parameter model)

```
python oracle.py --out_dir results/oracle_medium
python oracle.py --degraded_dir Dense_Fog --out_dir results/oracle_dense
python oracle.py --config configs/reside.json --out_dir results/oracle_reside
```
For every test image it grid-searches β and a gray airlight against the clear image and reports the
inversion PSNR (the "Oracle (β, L)" row of Table 5) and the model-fit PSNR of the re-fogged clear image
against the foggy one. A model-fit PSNR far below about 50 dB shows that the fog was not made by the
operator Fogusion inverts.

## Settings

All settings are in `configs/fog.json` and `configs/reside.json`. Any of them can be changed with
`--set key=value`, e.g. `--set beta_init=0.1`.

## Folder layout

```
configs/           fog.json (fog benchmark), reside.json (RESIDE-6K)
fogusion/          the method: data loader, fog physics, denoiser, solver (loop), metrics
evaluate.py        testing: PSNR, LPIPS, paired tests, saved images
oracle.py          best (β, L) against the ground truth: inversion and model-fit PSNR
make_depth.py      MiDaS depth maps for a folder of images
make_sample.py     copy a few test images for a quick local test
scripts/           test.ps1 (the same test commands for Windows PowerShell)
```

## Citation

```
@article{qammar_fogusion,
  title  = {Fogusion: Fusing Physics and Diffusion Priors to See Through Fog},
  author = {Qammar, Ajreen},
  year   = {2026}
}
```
