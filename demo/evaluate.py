#!/usr/bin/env python3
"""Score restored images against ground truth, next to the bilinear baseline.

    python demo/evaluate.py --input_dir samples/input --restored_dir out --gt_dir samples/GT
"""
import argparse, glob, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from kla_core import BilinearNet, psnr_np, ssim_np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("input_dir", "restored_dir", "gt_dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--summary", action="store_true", help="print only the average")
    a = ap.parse_args()
    rows = []
    print(f"{'image':<12}{'bilinear PSNR':>15}{'ours PSNR':>12}{'bilinear SSIM':>16}{'ours SSIM':>12}")
    for p in sorted(glob.glob(os.path.join(a.restored_dir, "*.npy"))):
        n = os.path.basename(p)
        gt = np.load(os.path.join(a.gt_dir, n)).astype(np.float32)
        lr = np.load(os.path.join(a.input_dir, n)).astype(np.float32)
        ours = np.load(p)
        base = BilinearNet()(torch.from_numpy(lr)[None, None], clamp=True)[0, 0].detach().numpy()
        r = (psnr_np(base, gt), psnr_np(ours, gt), ssim_np(base, gt), ssim_np(ours, gt))
        rows.append(r)
        if not a.summary:
            print(f"{n[:-4]:<12}{r[0]:>12.2f} dB{r[1]:>9.2f} dB{r[2]:>16.3f}{r[3]:>12.3f}")
    if not rows:
        sys.exit(f"no .npy files in {a.restored_dir}")
    m = np.mean(rows, 0)
    print(f"{f'MEAN of {len(rows)}':<12}{m[0]:>12.2f} dB{m[1]:>9.2f} dB{m[2]:>16.3f}{m[3]:>12.3f}")


if __name__ == "__main__":
    main()
