"""
Training, validation, test evaluation, and ONNX export pipeline for AhmedReIDNet
on the CUHK03 dataset (archive/pairs.csv + archive/archive/images_labeled).

Usage (from d:/RESEARCH):
  python ml/train.py --epochs 8 --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CUHK03PairsDataset, build_identity_splits, preload_image_cache
from export_onnx import export_to_onnx
from model import AhmedReIDNet, count_parameters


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
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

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


def main():
    parser = argparse.ArgumentParser(description="Train Ahmed et al. (CVPR 2015) Re-ID model")
    parser.add_argument("--pairs-csv", type=Path, default=Path("archive/pairs.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("archive/archive/images_labeled"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--onnx-out", type=Path, default=Path("web/public/models/reid_ahmed2015.onnx"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-pairs", type=int, default=0, help="0 = use all identity-disjoint train pairs")
    parser.add_argument("--max-val-pairs", type=int, default=0, help="0 = use all val pairs each epoch")
    parser.add_argument("--hard-negative-epochs", type=int, default=2, help="Fine-tune FC head on hard negatives")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    t0 = time.time()
    splits = build_identity_splits(args.pairs_csv, seed=args.seed)
    if args.max_train_pairs > 0 and len(splits["train"]) > args.max_train_pairs:
        half = args.max_train_pairs // 2
        pos = splits["train"][splits["train"]["label"] == 1].sample(n=half, random_state=args.seed)
        neg = splits["train"][splits["train"]["label"] == 0].sample(n=args.max_train_pairs - half, random_state=args.seed)
        splits["train"] = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    if args.max_val_pairs > 0 and len(splits["val"]) > args.max_val_pairs:
        half_v = args.max_val_pairs // 2
        pos_v = splits["val"][splits["val"]["label"] == 1].sample(n=half_v, random_state=args.seed)
        neg_v = splits["val"][splits["val"]["label"] == 0].sample(n=args.max_val_pairs - half_v, random_state=args.seed)
        splits["val"] = pd.concat([pos_v, neg_v], ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    split_summary = {}
    all_filenames: list[str] = []
    for name, df in splits.items():
        all_filenames.extend(df["image1"].tolist())
        all_filenames.extend(df["image2"].tolist())
        split_summary[name] = {
            "pairs": int(len(df)),
            "pos_same": int((df["label"] == 1).sum()),
            "neg_diff": int((df["label"] == 0).sum()),
        }
    print("Identity-disjoint split summary:", json.dumps(split_summary, indent=2))

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cache_file = args.artifacts_dir / f"cache_{args.images_dir.name}_60x160.npz"
    print(f"Loading/building 60x160 image cache ({cache_file})...")
    image_cache = preload_image_cache(all_filenames, args.images_dir, cache_file=cache_file)
    print(f"Cached {len(image_cache)} unique images in {time.time() - t0:.1f}s")

    train_ds = CUHK03PairsDataset(splits["train"], image_cache, augment=True, seed=args.seed)
    val_ds = CUHK03PairsDataset(splits["val"], image_cache, augment=False, seed=args.seed)
    test_ds = CUHK03PairsDataset(splits["test"], image_cache, augment=False, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AhmedReIDNet(dropout_p=0.25).to(device)
    print(f"AhmedReIDNet parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: (1.0 + 1e-4 * step) ** (-0.75)
        )

    best_val_acc = -1.0
    best_ckpt = args.artifacts_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for img1, img2, labels in train_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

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
        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_metrics = evaluate(model, val_loader, criterion, device)
        ep_sec = time.time() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_acc, 5),
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "seconds": round(ep_sec, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} val_f1={row['val_f1']:.4f} "
            f"({row['seconds']:.1f}s)"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics}, best_ckpt)

    # Load best checkpoint for optional hard negative mining + test evaluation
    best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    if args.hard_negative_epochs > 0:
        print("Running Section 6.2 Hard Negative Mining on FC layers...")
        model.eval()
        train_eval_loader = DataLoader(
            CUHK03PairsDataset(splits["train"], image_cache, augment=False),
            batch_size=args.batch_size,
            shuffle=False,
        )
        hard_scores = []
        labels_arr = splits["train"]["label"].to_numpy()
        with torch.no_grad():
            for img1, img2, _ in train_eval_loader:
                probs = torch.softmax(model(img1.to(device), img2.to(device)), dim=1)[:, 1].cpu().numpy()
                hard_scores.append(probs)
        p_same = np.concatenate(hard_scores)

        pos_idx = np.where(labels_arr == 1)[0]
        neg_idx = np.where(labels_arr == 0)[0]
        # Hardest negatives = negative pairs with highest predicted P(Same)
        hard_neg_order = neg_idx[np.argsort(-p_same[neg_idx])]
        selected_neg = hard_neg_order[: len(pos_idx)]
        hnm_idx = np.concatenate([pos_idx, selected_neg])
        hnm_df = splits["train"].iloc[hnm_idx].reset_index(drop=True)

        hnm_loader = DataLoader(
            CUHK03PairsDataset(hnm_df, image_cache, augment=True, seed=args.seed + 1),
            batch_size=args.batch_size,
            shuffle=True,
        )
        # Freeze conv layers, retrain top FC layers as recommended in Footnote 1 of paper
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc")

        hnm_opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 0.3, weight_decay=5e-4)
        for h_ep in range(1, args.hard_negative_epochs + 1):
            model.train()
            for img1, img2, labels in hnm_loader:
                hnm_opt.zero_grad()
                loss = criterion(model(img1.to(device), img2.to(device)), labels.to(device))
                loss.backward()
                hnm_opt.step()
            val_metrics = evaluate(model, val_loader, criterion, device)
            print(f"HNM Epoch {h_ep}/{args.hard_negative_epochs} | val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f}")
            if val_metrics["accuracy"] >= best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                torch.save({"model_state_dict": model.state_dict(), "epoch": f"hnm-{h_ep}", "val_metrics": val_metrics}, best_ckpt)

        # Unfreeze all parameters again before export
        for param in model.parameters():
            param.requires_grad = True
        best_state = torch.load(best_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])

    test_metrics = evaluate(model, test_loader, criterion, device)
    print("Final Identity-Disjoint Test Metrics:", json.dumps(test_metrics, indent=2))

    onnx_info = export_to_onnx(best_ckpt, args.onnx_out)
    print("Exported ONNX:", json.dumps(onnx_info, indent=2))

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
    report_path = args.artifacts_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved training report to {report_path}")


if __name__ == "__main__":
    main()
