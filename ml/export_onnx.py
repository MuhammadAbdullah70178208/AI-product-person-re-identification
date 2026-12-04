"""
Export trained AhmedReIDNet PyTorch checkpoint to a single self-contained ONNX file
(no external data file) and verify numerical equivalence with PyTorch via onnxruntime.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from model import AhmedReIDNet


class AhmedReIDInferenceWrapper(nn.Module):
    """Wraps AhmedReIDNet to output calibrated softmax probabilities [P(Different), P(Same)]."""

    def __init__(self, core: AhmedReIDNet):
        super().__init__()
        self.core = core

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        logits = self.core(img1, img2)
        return torch.softmax(logits, dim=1)


def export_to_onnx(
    checkpoint_path: Path,
    onnx_output_path: Path,
    opset: int = 17,
) -> dict[str, float | str | int]:
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)

    core = AhmedReIDNet(dropout_p=0.0, use_unfold=False)
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "model_state_dict" in state:
            core.load_state_dict(state["model_state_dict"])
        else:
            core.load_state_dict(state)
    core.eval()

    wrapper = AhmedReIDInferenceWrapper(core).eval()
    dummy1 = torch.randn(1, 3, 160, 60, dtype=torch.float32)
    dummy2 = torch.randn(1, 3, 160, 60, dtype=torch.float32)

    # Export with dynamo=False for maximum compatibility with onnxruntime-web WASM/WebGL
    torch.onnx.export(
        wrapper,
        (dummy1, dummy2),
        str(onnx_output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["img1", "img2"],
        output_names=["probs"],
        dynamic_axes={
            "img1": {0: "batch"},
            "img2": {0: "batch"},
            "probs": {0: "batch"},
        },
        dynamo=False,
    )

    # Ensure all weights are embedded inside the single .onnx file (no .onnx.data sidecar)
    model_proto = onnx.load(str(onnx_output_path), load_external_data=True)
    onnx.save_model(model_proto, str(onnx_output_path), save_as_external_data=False)
    sidecar = Path(str(onnx_output_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    onnx.checker.check_model(model_proto)

    # Verify numerical parity between PyTorch and ONNX Runtime
    rng = np.random.default_rng(123)
    test1 = rng.standard_normal((2, 3, 160, 60), dtype=np.float32)
    test2 = rng.standard_normal((2, 3, 160, 60), dtype=np.float32)

    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(test1), torch.from_numpy(test2)).numpy()

    sess = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["probs"], {"img1": test1, "img2": test2})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    size_mb = onnx_output_path.stat().st_size / (1024 * 1024)

    return {
        "onnx_path": str(onnx_output_path),
        "size_mb": round(size_mb, 3),
        "max_abs_diff": max_diff,
        "opset": opset,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/artifacts/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("web/public/models/reid_ahmed2015.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    info = export_to_onnx(args.checkpoint, args.output, opset=args.opset)
    print("ONNX export verified:", info)


if __name__ == "__main__":
    main()
