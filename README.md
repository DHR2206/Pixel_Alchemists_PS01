# Speckless: image restoration

Restores small, noisy greyscale photos at twice the size, using a 3.74M-parameter neural network. Built by team Pixel Alchemists for the KLA challenge (PS-01) at the SEMICON India Hackathon 2026.

**[Try it in your browser](https://aryankanani.github.io/speckless-image-restoration/)** · **[Watch the demo (1 min 51 s)](docs/demo.mp4)**

<p align="center">
  <img src="docs/compare.webp" width="480" alt="Divider moving across a coffee cup photo: noisy input on the left, restored output on the right"><br>
  <em>Left: degraded input. Right: model output. Recorded from the live demo.</em>
</p>

## What it does

The challenge gave pairs of images: a 128x128 photo damaged by noise and shrinking, and the clean 256x256 original. The task was to recover the original from the damaged copy, without being told how the damage was done.

This project:

1. **measures the damage** from the image pairs: how the photo was shrunk, and how the noise grows with brightness
2. **trains a network to undo it**, removing the noise and doubling the size in one step
3. **checks the answer** by shrinking it again and comparing it with the noisy input

You can use it from the command line on a folder of images, or on the website, where the same trained model runs on your own device and photos are not uploaded.

## Results

Average over 256 held-out validation images:

| Method | PSNR (higher is better) | SSIM (higher is better) | LPIPS (lower is better) |
|---|---|---|---|
| Bicubic upscaling | 23.00 dB | 0.554 | 0.438 |
| Bilinear upscaling | 24.75 dB | 0.615 | 0.388 |
| **This model** | **28.57 dB** | **0.787** | **0.256** |

PSNR is up **3.82 dB** over bilinear upscaling. No image scored a lower PSNR than bilinear, and the middle (median) gain is 2.9 dB. The model row uses the default setting, 4-way self-ensemble. Full numbers are in [`results/results.json`](results/results.json).

<details>
<summary>See 11 validation images: input, output and ground truth</summary>
<p align="center"><img src="results_collage.png" width="700" alt="Grid of 11 validation images showing degraded input, restored output and ground truth"></p>
</details>

## What makes it different

General upscalers such as [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) are trained on randomly generated damage, so they can handle many kinds. This project measures the actual damage first and trains a small network only for that.

Both models on the same 256 held-out images:

| | PSNR | SSIM | LPIPS (lower is better) | Parameters |
|---|---|---|---|---|
| Real-ESRGAN x2plus | 25.06 dB | 0.678 | 0.269 | 16.7M |
| **This model** | **28.57 dB** | **0.787** | **0.256** | **3.7M** |

This model has the higher PSNR on 255 of the 256 images. The difference is easiest to see in bright areas, where the noise is strongest:

| Noisy | Real-ESRGAN | This model | Original |
|---|---|---|---|
| ![Noisy rocket](docs/figures/rocket-noisy.png) | ![Real-ESRGAN result with speckle on the rocket](docs/figures/rocket-realesrgan.png) | ![This model's result with a clean rocket](docs/figures/rocket-ours.png) | ![Original rocket](docs/figures/rocket-original.png) |

**What this does and does not show:** Real-ESRGAN was not trained on this damage, and this model was. Real-ESRGAN suits a wider range of photos, and can look sharper because it fills in likely detail. This model stays closer to what was really there, which matters more for inspection. To repeat the PSNR and SSIM comparison, see [`demo/compare_realesrgan.py`](demo/compare_realesrgan.py).

## Quick start

Use Python 3.11 or 3.12. The pinned NumPy has no ready-made build for 3.13.

```bash
git clone https://github.com/DHR2206/Pixel_Alchemists_PS01.git
cd Pixel_Alchemists_PS01
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows with an NVIDIA GPU, run this **before** the last line, because the default Windows build of PyTorch is CPU-only:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

Restore the five sample photos, then score them:

```bash
python inference.py --input_dir samples/input --output_dir out
python demo/evaluate.py --input_dir samples/input --restored_dir out --gt_dir samples/GT
```

Expected averages: 25.30 dB for bilinear upscaling and 30.35 dB for the model. These are [public test photos](samples/README.md), not KLA data.

## Website

The site in [`docs/`](docs/) runs an ONNX copy of the same trained model. Pick a photo and it is shrunk, made noisy with the measured model, restored, and scored against the original, all in the browser. The work happens in a background worker, so the page stays responsive. It uses WebGPU where available, with a half-precision copy of the model if the graphics card supports it, and the CPU otherwise. Photos are restored to 256x256, or 512x512 on faster graphics cards.

To run it locally, then open http://127.0.0.1:8000:

```bash
python -m http.server -d docs
```

After changing the weights, run `python demo/export_onnx.py` to rebuild both ONNX files. It also checks them against PyTorch. The scores and noise measurements shown on the site are in `docs/data.json`.

<p align="center"><img src="docs/demo-page.jpg" width="800" alt="Website with a large before and after photo, thumbnails, a noise control and a table of scores"></p>

## Restore your own images

```bash
python inference.py --input_dir path/to/images --output_dir path/to/output
```

| | |
|---|---|
| **Reads** | `.npy` (float, may go outside 0 to 1), `.png`, `.tif`, `.jpg`, `.bmp`. Colour is converted to greyscale. |
| **Writes** | `<name>.npy` (float32, 0 to 1) and a 16-bit preview in `png/<name>.png` |
| **Size** | Any height and width; output is exactly 2x |

If two inputs share a name, such as `a.npy` and `a.png`, the second overwrites the first.

| Option | Default | What it does |
|---|---|---|
| `--self_ensemble` | `4` | Averages 1, 4 or 8 flipped copies. `1` is about 4x faster and scores almost the same. |
| `--batch_size` | `16` | Lower it if the GPU runs out of memory |
| `--device` | GPU if available | `cpu` also works, but is slow |
| `--fp32` | off | Full precision instead of fp16 on the GPU |
| `--no_png` | off | Skip the previews |
| `--weights` | `weights/model.pt` | Use another checkpoint |

## How it works

The main idea is to **measure how the images were damaged, then train a network to undo exactly that**.

```mermaid
flowchart LR
    A[Noisy input<br>H x W] --> B[Even out<br>the noise]
    B --> C[20 residual blocks<br>with channel attention]
    C --> D[PixelShuffle x2]
    A --> E[Bilinear x2]
    D --> F(("+"))
    E --> F
    F --> G[Check against<br>the input]
    G --> H[Restored<br>2H x 2W]
```

1. **Measure the blur.** The noise averages out to zero whatever order the damage was applied in, so ordinary least squares on image pairs recovers the 6x6 downsampling kernel.
2. **Measure the noise.** Noise variance grows with brightness: `Var = 0.0332² + 0.1606² · brightness²` (R² = 0.987). About 40% of it enters before downsampling.
3. **Even out the noise.** The transform `asinh(ss·x/sg)/ss` makes the noise equally strong at every brightness, so the network solves one problem instead of many. It also keeps negative input values.
4. **Restore.** The network learns a correction on top of bilinear upscaling. Its last layer starts at zero, so training begins at the bilinear baseline.
5. **Check against the input.** The estimate is passed back through the measured blur, and a small layer corrects the difference.

![Measured kernel and noise fit](results/calibration.png)

## Robustness

Tested on synthetic damage that differs from what was measured:

| Noise strength | 0.70x | 0.85x | 1.00x | 1.20x | 1.40x |
|---|---|---|---|---|---|
| PSNR | 29.97 | 29.44 | 28.92 | 28.31 | 27.62 |
| SSIM | 0.799 | 0.789 | 0.778 | 0.764 | 0.748 |

| Downsampling kernel | Measured | 2x2 average | Bicubic, no anti-aliasing |
|---|---|---|---|
| PSNR | 28.92 | 28.55 | 29.05 |
| SSIM | 0.778 | 0.765 | 0.785 |

## Speed

Time per image, from reading the file to saving the `.npy` result (`--no_png`):

| Setting | Tesla T4 | Laptop RTX 2050 (4 GB) |
|---|---|---|
| `--self_ensemble 1` | 17.6 ms | 33.3 ms |
| `--self_ensemble 4` (default) | 70.3 ms | 108.0 ms |

The laptop figures are for 256 images at batch 16. The T4 figures are from [`results/runtime.json`](results/runtime.json), at batch 16 and batch 8.

## Limitations

- **Fine texture is smoothed.** Grass, foliage and rock improve least: 19 of the 256 validation images gained under 0.5 dB. On the website's grass photo it scores about the same as ordinary enlarging.
- **Much heavier noise is not fully removed.** Training varied the noise by about 0.75x to 1.33x. At 1.6x some grain stays, and one grass photo scored 18.74 dB against 19.20 dB for bilinear upscaling.
- **Not tested on real chip images.** The challenge is about semiconductor inspection, but the dataset supplied is greyscale photos of everyday scenes.
- **It is tuned to one kind of damage:** 2x downsampling plus brightness-dependent noise. It is not a general photo enhancer.
- **Greyscale only.**

## Training

```bash
python train.py --data_dir path/to/train --out_dir runs/repro
```

`path/to/train` needs `GT/` and `NoisyLR/` folders with matching `.npy` names. The dataset came from the hackathon organisers and is not included here. The default budget is 25 hours; `--budget_min` changes it.

Half of each batch is real pairs. The other half is clean images damaged on the fly with the measured model, varied slightly to improve robustness. The loss is Charbonnier + 0.15 · (1 − SSIM) + 0.05 · FFT amplitude.

> **Difference from the submitted model:** `configs/config.json` also sets a late LPIPS loss and an auxiliary loss. `train.py` does not apply either, so retraining with it may not match the submitted checkpoint exactly.

Trained on 2x Tesla T4 with only the KLA paired dataset and no pretrained weights. LPIPS uses a pretrained AlexNet.

## Project layout

```text
inference.py               restore a folder of images
train.py                   train from scratch
src/kla_core.py            model, noise measurement, losses and file handling
docs/                      website, demo video and images
demo/                      scoring, Real-ESRGAN comparison and ONNX export
samples/                   five public photos to try
configs/                   settings and measured damage values
weights/model.pt           trained model
results/                   metrics, plots and 12 restored validation images
create_results_collage.py  builds results_collage.png
```

`inference.py` contains its own copy of `src/kla_core.py`, so it runs as a single file. Change both together.

## What was checked

On 28 December 2026, on Windows 11 with an RTX 2050, Python 3.11 and PyTorch 2.10.0:

- The results table was reproduced on all 256 original validation images. PSNR came within 0.001 dB of the first run, SSIM matched to four decimals, and the model's LPIPS came within 0.0003.
- The 12 saved outputs in `results/restored_val/` match a fresh run to within 0.0005 per pixel.
- The browser model matches PyTorch to within 0.000001 per pixel, and its half-precision copy to within 0.002.
- GPU, CPU, fp32, all three self-ensemble settings, odd and non-square sizes, and `.npy`, PNG, TIFF and JPG inputs all ran correctly.
- `train.py` ran from data loading to a saved checkpoint in a 30-second test. Full training and the robustness tables were not repeated.

## References

- Lim et al., *Enhanced Deep Residual Networks for Single Image Super-Resolution* (EDSR), CVPRW 2017
- Wang et al., *ECA-Net: Efficient Channel Attention*, CVPR 2020
- Monga et al., *Algorithm Unrolling*, IEEE Signal Processing Magazine, 2021
- Wang et al., *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*, ICCVW 2021
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018
- Chen et al., *Simple Baselines for Image Restoration* (NAFNet), ECCV 2022
- Zhai et al., *A Comprehensive Review of Deep Learning-Based Real-World Image Restoration*, IEEE Access, 2023

## Team

[DHR2206](https://github.com/DHR2206) and [AryanKanani](https://github.com/AryanKanani)
