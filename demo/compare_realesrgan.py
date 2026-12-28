#!/usr/bin/env python3
"""Run Real-ESRGAN x2plus on the same noisy images and score it next to this model.

    pip install spandrel
    # weights: github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
    python inference.py --input_dir val/NoisyLR --output_dir out
    python demo/compare_realesrgan.py --input_dir val/NoisyLR --restored_dir out --gt_dir val/GT

Real-ESRGAN expects 0-1 colour input, so values are clipped, repeated over three
channels, and its output is averaged back to grey.
"""
import argparse, glob, os, sys

import numpy as np
import torch
from spandrel import ModelLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from kla_core import psnr_np, ssim  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("input_dir", "restored_dir", "gt_dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--weights", default="RealESRGAN_x2plus.pth")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False  # reduced precision on newer GPUs shifts SSIM by 0.006
    net = ModelLoader().load_from_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True)).model.to(dev).eval()
    size = lambda n: sum(p.numel() for p in n.parameters()) / 1e6

    half = dev == "cuda"
    if half:
        net = net.half()

    files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(a.input_dir, "*.npy")))]
    rows, sizes = [], {}
    for n in files:  # batch images of the same size together
        sizes.setdefault(np.load(os.path.join(a.input_dir, n), mmap_mode="r").shape, []).append(n)
    batches = [v[i:i + 8] for v in sizes.values() for i in range(0, len(v), 8)]
    with torch.no_grad():
        for names in batches:
            t = lambda d: torch.from_numpy(np.stack([np.load(os.path.join(d, n)) for n in names]).astype(np.float32))[:, None].to(dev)
            gt, ours, x = t(a.gt_dir), t(a.restored_dir), t(a.input_dir).clamp(0, 1).repeat(1, 3, 1, 1)
            other = net(x.half() if half else x).float().clamp(0, 1).mean(1, keepdim=True)
            for o, u, g in zip(other.split(1), ours.split(1), gt.split(1)):
                c = g.cpu().numpy()
                rows.append([psnr_np(o.cpu().numpy(), c), psnr_np(u.cpu().numpy(), c), float(ssim(o, g)), float(ssim(u, g))])
    if not rows:
        sys.exit(f"no .npy files in {a.input_dir}")
    r = np.array(rows)
    m = r.mean(0)
    print(f"{'':<14}{'PSNR':>10}{'SSIM':>9}{'size':>10}")
    print(f"{'Real-ESRGAN':<14}{m[0]:>7.2f} dB{m[2]:>9.3f}{size(net):>9.1f}M")
    print(f"{'ours':<14}{m[1]:>7.2f} dB{m[3]:>9.3f}{3.7:>9.1f}M")
    print(f"ours has the higher PSNR on {(r[:, 1] > r[:, 0]).sum()} of {len(r)} images")


if __name__ == "__main__":
    main()
