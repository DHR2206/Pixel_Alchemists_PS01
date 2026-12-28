#!/usr/bin/env python3
"""Export weights/model.pt to ONNX for the website, and check it gives the same output.

Writes docs/model.onnx (full precision) and docs/model-fp16.onnx (half precision, for
browsers whose graphics card supports it). Both take and return ordinary float32.

    pip install onnx onnxruntime
    python demo/export_onnx.py
"""
import os, sys, warnings

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kla_core import ECA, build_net  # noqa: E402

import onnxruntime  # noqa: E402


def eca_two_step(self, x):
    """ECA with the average taken over rows, then columns. Same result, but summing a
    whole feature map at once overflows half precision in browsers and gives NaN."""
    y = self.conv(x.mean(3, keepdim=True).mean(2, keepdim=True).squeeze(-1).transpose(1, 2))
    return x * torch.sigmoid(y.transpose(1, 2).unsqueeze(-1))


class Half(torch.nn.Module):
    """The network in half precision, with float32 in and out."""

    def __init__(self, net):
        super().__init__()
        self.net = net.half()
        for m in self.net.modules():
            if isinstance(m, ECA):
                m.forward = eca_two_step.__get__(m)

    def forward(self, x):
        return self.net(x.half()).float()


def load():
    ck = torch.load(os.path.join(ROOT, "weights", "model.pt"), map_location="cpu", weights_only=False)
    net = build_net(ck["cfg"], dict(ck["calib"], K=np.array(ck["calib"]["K"])))
    net.load_state_dict(ck["model"])
    return net.eval()


# PyTorch's exporter has no rule for asinh, although ONNX has the operator.
torch.onnx.register_custom_op_symbolic("::asinh", lambda g, x: g.op("Asinh", x), 17)

reference = load()
for name, model, limit in (("model.onnx", load(), 1e-3), ("model-fp16.onnx", Half(load()), 2e-2)):
    out = os.path.join(ROOT, "docs", name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, torch.zeros(1, 1, 16, 16), out, opset_version=17, dynamo=False,
                          input_names=["degraded"], output_names=["restored"],
                          dynamic_axes={"degraded": {2: "h", 3: "w"}, "restored": {2: "h2", 3: "w2"}})
    sess = onnxruntime.InferenceSession(out, providers=["CPUExecutionProvider"])
    for h, w in ((128, 128), (96, 160)):
        x = np.random.default_rng(0).uniform(-0.1, 1.5, (1, 1, h, w)).astype(np.float32)
        with torch.no_grad():
            a = reference(torch.from_numpy(x)).numpy()
        diff = np.abs(a - sess.run(None, {"degraded": x})[0]).max()
        print(f"{name} {h}x{w}: largest difference from PyTorch {diff:.1e}")
        assert diff < limit
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
