"""
Training, validation, test evaluation, and INT8 ONNX export pipeline for AhmedReIDNet
on the CUHK03 dataset (archive/pairs.csv + archive/archive/images_labeled).

Usage (from d:/RESEARCH):
  python ml/train.py --epochs 8 --batch-size 128 --max-train-pairs 5000 --max-val-pairs 1500
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CUHK03PairsDataset, build_identity_splits, load_image_uint8, preload_image_cache
from model import AhmedReIDNet, count_parameters


class AhmedReIDInferenceWrapper(nn.Module):
    """Wraps AhmedReIDNet to output calibrated softmax probabilities [P(Different), P(Same)]."""

    def __init__(self, core: AhmedReIDNet):
        super().__init__()
        self.core = core

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.core(img1, img2), dim=1)


def export_to_onnx(
    checkpoint_path: Path,
    onnx_output_path: Path,
    quantize_int8: bool = True,
    opset: int = 17,
) -> dict[str, float | str | int | bool]:
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    core = AhmedReIDNet(dropout_p=0.0, use_unfold=False)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    core.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    core.eval()

    wrapper = AhmedReIDInferenceWrapper(core).eval()
    dummy1 = torch.randn(1, 3, 160, 60, dtype=torch.float32)
    dummy2 = torch.randn(1, 3, 160, 60, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "fp32.onnx"
        torch.onnx.export(
            wrapper,
            (dummy1, dummy2),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["img1", "img2"],
            output_names=["probs"],
            dynamic_axes={"img1": {0: "batch"}, "img2": {0: "batch"}, "probs": {0: "batch"}},
            dynamo=False,
        )
        proto = onnx.load(str(fp32_path), load_external_data=True)
        onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
        onnx.checker.check_model(proto)

        fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 3)
        if quantize_int8:
            quantize_dynamic(str(fp32_path), str(onnx_output_path), weight_type=QuantType.QUInt8)
        else:
            onnx_output_path.write_bytes(fp32_path.read_bytes())

    rng = np.random.default_rng(123)
    test1 = rng.standard_normal((2, 3, 160, 60), dtype=np.float32)
    test2 = rng.standard_normal((2, 3, 160, 60), dtype=np.float32)
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(test1), torch.from_numpy(test2)).numpy()

    sess = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["probs"], {"img1": test1, "img2": test2})[0]
    return {
        "onnx_path": str(onnx_output_path),
        "size_mb": round(onnx_output_path.stat().st_size / (1024 * 1024), 3),
        "fp32_size_mb": fp32_size_mb,
        "quantized_int8": quantize_int8,
        "max_abs_diff": float(np.max(np.abs(pt_out - ort_out))),
        "opset": opset,
    }


def evaluate_onnx(onnx_path: Path, loader: DataLoader) -> dict[str, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tp = fp = tn = fn = total = 0
    for img1, img2, labels in loader:
        probs = sess.run(["probs"], {"img1": img1.numpy(), "img2": img2.numpy()})[0]
        preds = np.argmax(probs, axis=1)
        y = labels.numpy()
        total += len(y)
        tp += int(((preds == 1) & (y == 1)).sum())
        fp += int(((preds == 1) & (y == 0)).sum())
        tn += int(((preds == 0) & (y == 0)).sum())
        fn += int(((preds == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, total)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "int8_test_accuracy": round(acc, 5),
        "int8_test_precision": round(prec, 5),
        "int8_test_recall": round(rec, 5),
        "int8_test_f1": round(f1, 5),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    tp = fp = tn = fn = 0

    with torch.no_grad():
        for img1, img2, labels in loader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            logits = model(img1, img2)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            tp += int(((preds == 1) & (labels == 1)).sum().item())
            fp += int(((preds == 1) & (labels == 0)).sum().item())
            tn += int(((preds == 0) & (labels == 0)).sum().item())
            fn += int(((preds == 0) & (labels == 1)).sum().item())

    acc = (tp + tn) / max(1, total_samples)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "loss": round(total_loss / max(1, total_samples), 5),
        "accuracy": round(acc, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "samples": total_samples,
    }


def _cap_balanced_pairs(df: pd.DataFrame, max_pairs: int, seed: int) -> pd.DataFrame:
    if max_pairs <= 0 or len(df) <= max_pairs:
        return df
    half = max_pairs // 2
    pos = df[df["label"] == 1].sample(n=half, random_state=seed)
    neg = df[df["label"] == 0].sample(n=max_pairs - half, random_state=seed)
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Train Ahmed et al. (CVPR 2015) Re-ID model")
    parser.add_argument("--pairs-csv", type=Path, default=Path("archive/pairs.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("archive/archive/images_labeled"))
    parser.add_argument("--detected-dir", type=Path, default=None, help="Optional archive/archive/images_detected dir to double training pairs")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--onnx-out", type=Path, default=Path("web/public/models/reid_ahmed2015.onnx"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-pairs", type=int, default=0)
    parser.add_argument("--max-val-pairs", type=int, default=0)
    parser.add_argument("--hard-negative-epochs", type=int, default=2)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    print(f"Using device: {device}")

    t0 = time.time()
    splits = build_identity_splits(args.pairs_csv, seed=args.seed)
    splits["train"] = _cap_balanced_pairs(splits["train"], args.max_train_pairs, args.seed)
    splits["val"] = _cap_balanced_pairs(splits["val"], args.max_val_pairs, args.seed)

    base_filenames: list[str] = []
    for df in splits.values():
        base_filenames.extend(df["image1"].tolist())
        base_filenames.extend(df["image2"].tolist())

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    image_cache = preload_image_cache(base_filenames, args.images_dir)

    if args.detected_dir is not None and args.detected_dir.exists():
        det_files = {p.name for p in args.detected_dir.glob("*.png")}
        tr_df = splits["train"]
        mask = tr_df["image1"].isin(det_files) & tr_df["image2"].isin(det_files)
        det_df = tr_df[mask].copy()
        det_needed = sorted(set(det_df["image1"]) | set(det_df["image2"]))
        for name in det_needed:
            image_cache[f"det/{name}"] = load_image_uint8(args.detected_dir / name)
        det_df["image1"] = "det/" + det_df["image1"]
        det_df["image2"] = "det/" + det_df["image2"]
        splits["train"] = pd.concat([tr_df, det_df], ignore_index=True)

    split_summary = {
        name: {
            "pairs": int(len(df)),
            "pos_same": int((df["label"] == 1).sum()),
            "neg_diff": int((df["label"] == 0).sum()),
        }
        for name, df in splits.items()
    }
    print("Splits:", json.dumps(split_summary))

    loader_kw = {"num_workers": 2, "pin_memory": True} if device.type == "cuda" else {}
    train_loader = DataLoader(
        CUHK03PairsDataset(splits["train"], image_cache, augment=True, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=True,
        **loader_kw,
    )
    val_loader = DataLoader(
        CUHK03PairsDataset(splits["val"], image_cache, augment=False, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kw,
    )
    test_loader = DataLoader(
        CUHK03PairsDataset(splits["test"], image_cache, augment=False, seed=args.seed),
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kw,
    )

    model = AhmedReIDNet(dropout_p=0.25).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_acc = -1.0
    best_ckpt = args.artifacts_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = running_correct = running_total = 0

        for img1, img2, labels in train_loader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(img1, img2)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_total += bs

        scheduler.step()
        val_metrics = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, running_total), 5),
            "train_accuracy": round(running_correct / max(1, running_total), 5),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "seconds": round(time.time() - ep_t0, 2),
        }
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_acc={row['train_accuracy']:.4f} | val_acc={row['val_accuracy']:.4f}")
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save({"model_state_dict": model.state_dict()}, best_ckpt)

    best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    if args.hard_negative_epochs > 0:
        model.eval()
        train_eval_loader = DataLoader(CUHK03PairsDataset(splits["train"], image_cache, augment=False), batch_size=args.batch_size, shuffle=False, **loader_kw)
        hard_scores = []
        with torch.no_grad():
            for img1, img2, _ in train_eval_loader:
                hard_scores.append(torch.softmax(model(img1.to(device), img2.to(device)), dim=1)[:, 1].cpu().numpy())
        p_same = np.concatenate(hard_scores)
        labels_arr = splits["train"]["label"].to_numpy()
        pos_idx = np.where(labels_arr == 1)[0]
        neg_idx = np.where(labels_arr == 0)[0]
        selected_neg = neg_idx[np.argsort(-p_same[neg_idx])][: len(pos_idx)]
        hnm_df = splits["train"].iloc[np.concatenate([pos_idx, selected_neg])].reset_index(drop=True)
        hnm_loader = DataLoader(CUHK03PairsDataset(hnm_df, image_cache, augment=True, seed=args.seed + 1), batch_size=args.batch_size, shuffle=True, **loader_kw)

        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc")
        hnm_opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 0.3, weight_decay=5e-4)
        for _ in range(args.hard_negative_epochs):
            model.train()
            for img1, img2, labels in hnm_loader:
                hnm_opt.zero_grad()
                criterion(model(img1.to(device), img2.to(device)), labels.to(device)).backward()
                hnm_opt.step()
            val_metrics = evaluate(model, val_loader, criterion, device)
            if val_metrics["accuracy"] >= best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                torch.save({"model_state_dict": model.state_dict()}, best_ckpt)

        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True)["model_state_dict"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    onnx_info = export_to_onnx(best_ckpt, args.onnx_out, quantize_int8=not args.no_quantize)
    onnx_info.update(evaluate_onnx(args.onnx_out, test_loader))
    if best_ckpt.exists():
        best_ckpt.unlink()

    report = {
        "device": str(device),
        "total_seconds": round(time.time() - t0, 2),
        "parameters": count_parameters(model),
        "splits": split_summary,
        "history": history,
        "best_val_accuracy": best_val_acc,
        "test_metrics": test_metrics,
        "onnx": onnx_info,
    }
    (args.artifacts_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Done:", json.dumps({"test_metrics": test_metrics, "onnx": onnx_info}, indent=2))


if __name__ == "__main__":
    main()
