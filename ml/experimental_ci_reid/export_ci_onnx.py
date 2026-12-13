"""
Exports experimental CI_MobileNetV3Net strictly into experimental artifacts
(never touching web/public/models/) and verifies PyTorch vs ONNX numerical parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_DIR))

from experimental_ci_reid.model import CI_MobileNetV3Net


class CIEncoderOnly(nn.Module):
    def __init__(self, core: CI_MobileNetV3Net):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor):
        _, e, g, p, c = self.core.encode_features(x)
        return e, g, p, c


class CIPairHeadOnly(nn.Module):
    def __init__(self, core: CI_MobileNetV3Net):
        super().__init__()
        self.core = core

    def forward(self, e1, e2, g1, g2, p1, p2, c1, c2) -> torch.Tensor:
        return torch.softmax(self.core.compare_embeddings(e1, e2, g1, g2, p1, p2, c1, c2), dim=1)


def export_experimental_onnx(ckpt_path: Path | None, out_dir: Path, allow_untrained_smoke: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    core = CI_MobileNetV3Net(pretrained=False, num_ids=0, num_clothes=0, dropout_p=0.0)
    if ckpt_path is not None and ckpt_path.exists():
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state_dict"]
        clean_sd = {k: v for k, v in sd.items() if not k.startswith(("id_classifier.", "cloth_classifier."))}
        core.load_state_dict(clean_sd, strict=True)
    elif not allow_untrained_smoke:
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path} (pass --allow-untrained-smoke for graph test)")
    core.eval()

    enc = CIEncoderOnly(core).eval()
    head = CIPairHeadOnly(core).eval()
    dummy = torch.randn(2, 3, 160, 60)

    enc_path = out_dir / "ci_reid_encoder.onnx"
    head_path = out_dir / "ci_reid_pair_head.onnx"
    torch.onnx.export(
        enc, (dummy,), str(enc_path),
        input_names=["img"], output_names=["e", "g", "p", "conf"],
        dynamic_axes={n: {0: "batch"} for n in ["img", "e", "g", "p", "conf"]},
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(enc_path))

    with torch.no_grad():
        e1, g1, p1, c1 = enc(dummy)
        e2, g2, p2, c2 = enc(dummy.flip(0))

    torch.onnx.export(
        head, (e1, e2, g1, g2, p1, p2, c1, c2), str(head_path),
        input_names=["e1", "e2", "g1", "g2", "p1", "p2", "c1", "c2"], output_names=["probs"],
        dynamic_axes={n: {0: "batch"} for n in ["e1", "e2", "g1", "g2", "p1", "p2", "c1", "c2", "probs"]},
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(head_path))

    # Numerical parity check
    np_x = dummy.numpy()
    s_enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    s_head = ort.InferenceSession(str(head_path), providers=["CPUExecutionProvider"])
    oe, og, op, oc = s_enc.run(["e", "g", "p", "conf"], {"img": np_x})
    op_probs = s_head.run(["probs"], {
        "e1": oe, "e2": oe[::-1].copy(),
        "g1": og, "g2": og[::-1].copy(),
        "p1": op, "p2": op[::-1].copy(),
        "c1": oc, "c2": oc[::-1].copy(),
    })[0]
    with torch.no_grad():
        pt_probs = head(e1, e2, g1, g2, p1, p2, c1, c2).numpy()

    return {
        "encoder_path": str(enc_path),
        "encoder_mb": round(enc_path.stat().st_size / (1024 * 1024), 3),
        "pair_head_path": str(head_path),
        "pair_head_mb": round(head_path.stat().st_size / (1024 * 1024), 3),
        "max_abs_diff_emb": float(np.max(np.abs(e1.numpy() - oe))),
        "max_abs_diff_probs": float(np.max(np.abs(pt_probs - op_probs))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path(r"d:\RESEARCH\ml\experimental_ci_reid\artifacts\ci_mobilenetv3_prcc_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"d:\RESEARCH\ml\experimental_ci_reid\artifacts\onnx"))
    parser.add_argument("--allow-untrained-smoke", action="store_true")
    args = parser.parse_args()
    info = export_experimental_onnx(args.ckpt, args.out_dir, allow_untrained_smoke=args.allow_untrained_smoke)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
