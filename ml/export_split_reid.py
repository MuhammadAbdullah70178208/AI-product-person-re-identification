"""
Exports split encoder & pair-head ONNX modules from best_mobilenet_reid.pt so
browser WASM video/gallery scanning encodes each target/crop once in batches.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from model import EfficientNetB0ReIDNet, MobileNetV3ReIDNet


class EncoderOnly(nn.Module):
    def __init__(self, core: MobileNetV3ReIDNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        _, e, g, p = self.core.encode_features(x)
        return e, g, p


class PairHeadOnly(nn.Module):
    def __init__(self, core: MobileNetV3ReIDNet):
        super().__init__()
        self.core = core

    def forward(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> torch.Tensor:
        return torch.softmax(self.core.compare_embeddings(e1, e2, g1, g2, p1, p2), dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["mobilenet_v3", "efficientnet_b0"], default="efficientnet_b0")
    parser.add_argument("--ckpt", type=Path, default=Path("ml/artifacts/best_efficientnet_b0_reid.pt"))
    args = parser.parse_args()

    out_dir = Path("web/public/models")
    out_dir.mkdir(parents=True, exist_ok=True)

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    core = (
        EfficientNetB0ReIDNet(pretrained=False, num_classes=0)
        if args.backbone == "efficientnet_b0"
        else MobileNetV3ReIDNet(pretrained=False, num_classes=0)
    )
    core.load_state_dict({k: v for k, v in sd.items() if not k.startswith("id_classifier.")}, strict=True)
    core.eval()

    enc = EncoderOnly(core).eval()
    head = PairHeadOnly(core).eval()

    x_dummy = torch.randn(2, 3, 160, 60)
    enc_path = out_dir / "reid_encoder.onnx"
    torch.onnx.export(
        enc,
        (x_dummy,),
        str(enc_path),
        input_names=["img"],
        output_names=["e", "g", "p"],
        dynamic_axes={
            "img": {0: "batch"},
            "e": {0: "batch"},
            "g": {0: "batch"},
            "p": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(enc_path))

    with torch.no_grad():
        e1, g1, p1 = enc(x_dummy)
        e2, g2, p2 = enc(x_dummy.flip(0))
        ref_probs = torch.softmax(core(x_dummy, x_dummy.flip(0)), dim=1).numpy()

    head_path = out_dir / "reid_pair_head.onnx"
    torch.onnx.export(
        head,
        (e1, e2, g1, g2, p1, p2),
        str(head_path),
        input_names=["e1", "e2", "g1", "g2", "p1", "p2"],
        output_names=["probs"],
        dynamic_axes={n: {0: "batch"} for n in ["e1", "e2", "g1", "g2", "p1", "p2", "probs"]},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(head_path))

    s_enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    s_head = ort.InferenceSession(str(head_path), providers=["CPUExecutionProvider"])
    s_full = ort.InferenceSession(str(out_dir / "reid_ahmed2015.onnx"), providers=["CPUExecutionProvider"])

    np1 = x_dummy.numpy().astype(np.float32)
    np2 = x_dummy.flip(0).numpy().astype(np.float32)
    oe1, og1, op1 = s_enc.run(None, {"img": np1})
    oe2, og2, op2 = s_enc.run(None, {"img": np2})
    split_probs = s_head.run(None, {"e1": oe1, "e2": oe2, "g1": og1, "g2": og2, "p1": op1, "p2": op2})[0]
    full_probs = s_full.run(None, {"img1": np1, "img2": np2})[0]
    diff = float(np.max(np.abs(split_probs - full_probs)))

    print(
        f"reid_encoder.onnx: {enc_path.stat().st_size / (1024*1024):.3f} MB | "
        f"reid_pair_head.onnx: {head_path.stat().st_size / (1024*1024):.3f} MB | "
        f"max_diff_vs_full: {diff:.2e}"
    )
    assert diff < 1e-5, f"Parity mismatch: {diff}"


if __name__ == "__main__":
    main()
