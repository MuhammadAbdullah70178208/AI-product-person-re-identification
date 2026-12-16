"""
Evaluation, Rank-1 / mAP retrieval benchmarking, and chart generation
for CUHK03 Person Re-Identification models.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import build_identity_splits, build_query_gallery_split, load_image_uint8, preload_image_cache
from model import AhmedReIDNet, MobileNetV3ReIDNet


def compute_classification_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    loss: float | None = None,
) -> dict[str, float | int]:
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    total = int(len(labels))
    acc = (tp + tn) / max(1, total)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    out: dict[str, float | int] = {
        "accuracy": round(acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "fpr": round(fpr, 5),
        "fnr": round(fnr, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "samples": total,
    }
    if loss is not None:
        out["loss"] = round(float(loss), 5)
    return out


def _roc_and_pr_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = max(1, int((labels == 1).sum()))
    n_neg = max(1, int((labels == 0).sum()))
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    roc_auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    prec = tps / np.maximum(1, tps + fps)
    rec = tps / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    pr_auc = float(((rec - rec_prev) * prec).sum())
    return round(roc_auc, 5), round(pr_auc, 5)


def _hwc_to_tensor(img_hwc: np.ndarray) -> torch.Tensor:
    arr = img_hwc.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def _score_cmc_and_map(
    score_matrix: np.ndarray,
    query_pids: list[str],
    gallery_pids: list[str],
) -> dict[str, float | int]:
    """Compute Rank-1, Rank-5, Rank-10, and Mean Average Precision from Q x G scores."""
    g_pids = np.array(gallery_pids)
    rank1_hits = 0
    rank5_hits = 0
    rank10_hits = 0
    aps: list[float] = []

    for qi, q_pid in enumerate(query_pids):
        order = np.argsort(-score_matrix[qi])
        matches = (g_pids[order] == q_pid).astype(np.int32)
        n_rel = int(matches.sum())
        if n_rel == 0:
            continue
        if matches[0] == 1:
            rank1_hits += 1
        if matches[:5].any():
            rank5_hits += 1
        if matches[:10].any():
            rank10_hits += 1

        cum_hits = np.cumsum(matches)
        ranks = np.arange(1, len(matches) + 1)
        precisions = cum_hits / ranks
        ap = float((precisions * matches).sum() / n_rel)
        aps.append(ap)

    n_valid = max(1, len(aps))
    return {
        "rank1": round(rank1_hits / n_valid, 5),
        "rank5": round(rank5_hits / n_valid, 5),
        "rank10": round(rank10_hits / n_valid, 5),
        "mAP": round(float(np.mean(aps)) if aps else 0.0, 5),
        "queries": len(aps),
        "gallery_size": len(gallery_pids),
    }


@torch.no_grad()
def evaluate_retrieval_mobilenet(
    model: MobileNetV3ReIDNet,
    queries: list[tuple[str, str, str]],
    gallery: list[tuple[str, str, str]],
    image_cache: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float | int]:
    if not queries or not gallery:
        return {"rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "mAP": 0.0, "queries": 0, "gallery_size": 0}

    model.eval()
    all_names = sorted({item[0] for item in queries} | {item[0] for item in gallery})
    feats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for s in range(0, len(all_names), 128):
        bn = all_names[s : s + 128]
        xs = torch.stack([_hwc_to_tensor(image_cache[n]) for n in bn]).to(device)
        _, e, g, p = model.encode_features(xs)
        for i, n in enumerate(bn):
            feats[n] = (e[i].cpu(), g[i].cpu(), p[i].cpu())

    qe = torch.stack([feats[q[0]][0] for q in queries])
    qg = torch.stack([feats[q[0]][1] for q in queries])
    qp = torch.stack([feats[q[0]][2] for q in queries])

    ge = torch.stack([feats[g[0]][0] for g in gallery])
    gg = torch.stack([feats[g[0]][1] for g in gallery])
    gp = torch.stack([feats[g[0]][2] for g in gallery])

    cosine_scores = (qe @ ge.t()).numpy()
    cos_metrics = _score_cmc_and_map(cosine_scores, [q[1] for q in queries], [g[1] for g in gallery])

    # Pair-head ranking scores across queries x gallery
    n_q = len(queries)
    n_g = len(gallery)
    pair_scores = np.zeros((n_q, n_g), dtype=np.float32)
    ge_dev, gg_dev, gp_dev = ge.to(device), gg.to(device), gp.to(device)
    for qi in range(n_q):
        e1 = qe[qi : qi + 1].to(device).expand(n_g, -1)
        g1 = qg[qi : qi + 1].to(device).expand(n_g, -1)
        p1 = qp[qi : qi + 1].to(device).expand(n_g, -1, -1)
        logits = model.compare_embeddings(e1, ge_dev, g1, gg_dev, p1, gp_dev)
        pair_scores[qi] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    head_metrics = _score_cmc_and_map(pair_scores, [q[1] for q in queries], [g[1] for g in gallery])
    return {
        "rank1": head_metrics["rank1"],
        "rank5": head_metrics["rank5"],
        "rank10": head_metrics["rank10"],
        "mAP": head_metrics["mAP"],
        "cosine_rank1": cos_metrics["rank1"],
        "cosine_mAP": cos_metrics["mAP"],
        "queries": head_metrics["queries"],
        "gallery_size": head_metrics["gallery_size"],
    }


@torch.no_grad()
def evaluate_retrieval_ahmed(
    model: AhmedReIDNet,
    queries: list[tuple[str, str, str]],
    gallery: list[tuple[str, str, str]],
    image_cache: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float | int]:
    if not queries or not gallery:
        return {"rank1": 0.0, "rank5": 0.0, "rank10": 0.0, "mAP": 0.0, "queries": 0, "gallery_size": 0}

    model.eval()
    g_tensors = torch.stack([_hwc_to_tensor(image_cache[g[0]]) for g in gallery])
    scores = np.zeros((len(queries), len(gallery)), dtype=np.float32)

    for qi, (q_name, _, _) in enumerate(queries):
        q_t = _hwc_to_tensor(image_cache[q_name]).unsqueeze(0)
        q_probs: list[np.ndarray] = []
        for s in range(0, len(gallery), batch_size):
            gb = g_tensors[s : s + batch_size].to(device)
            qb = q_t.expand(len(gb), -1, -1, -1).to(device)
            logits = model(qb, gb)
            q_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        scores[qi] = np.concatenate(q_probs)

    return _score_cmc_and_map(scores, [q[1] for q in queries], [g[1] for g in gallery])


def save_evaluation_charts(
    history: list[dict[str, Any]],
    test_metrics: dict[str, Any],
    charts_dir: Path,
    mirror_dir: Path | None = None,
    cm_title: str = "Unseen Test Confusion Matrix",
) -> list[str]:
    """Render Loss Curve, Accuracy Curve, and Confusion Matrix PNGs."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})

    if history:
        epochs = [int(h["epoch"]) for h in history]
        tr_loss = [float(h["train_loss"]) for h in history]
        val_loss = [float(h["val_loss"]) for h in history]

        fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=160)
        ax.plot(epochs, tr_loss, marker="o", linewidth=2.0, color="#0f4c81", label="Train Loss")
        ax.plot(epochs, val_loss, marker="s", linewidth=2.0, color="#0d9488", label="Validation Loss")
        ax.set_title("Training vs. Validation Loss", fontsize=11, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        p = charts_dir / "loss_curve.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        generated.append(p.name)

        tr_acc = [float(h["train_accuracy"]) * 100.0 for h in history]
        val_acc = [float(h["val_accuracy"]) * 100.0 for h in history]
        val_f1 = [float(h.get("val_f1", 0.0)) * 100.0 for h in history]

        fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=160)
        ax.plot(epochs, tr_acc, marker="o", linewidth=2.0, color="#0f4c81", label="Train Accuracy (%)")
        ax.plot(epochs, val_acc, marker="s", linewidth=2.0, color="#16a34a", label="Validation Accuracy (%)")
        if any(v > 0 for v in val_f1):
            ax.plot(epochs, val_f1, linestyle="--", linewidth=1.6, color="#ea580c", label="Validation F1 (%)")
        ax.set_title("Training & Validation Accuracy", fontsize=11, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(40, 102)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        p = charts_dir / "accuracy_curve.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        generated.append(p.name)

    tn = int(test_metrics.get("tn", 0))
    fp = int(test_metrics.get("fp", 0))
    fn = int(test_metrics.get("fn", 0))
    tp = int(test_metrics.get("tp", 0))
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    total = max(1, int(cm.sum()))

    fig, ax = plt.subplots(figsize=(5.0, 4.0), dpi=160)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, int(cm.max())))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    labels = ["Different (0)", "Same (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(cm_title, fontsize=10, fontweight="bold", color="#0f172a")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontweight="bold",
                fontsize=10,
            )
    fig.tight_layout()
    p = charts_dir / "confusion_matrix.png"
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    generated.append(p.name)

    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        for name in generated:
            shutil.copy2(charts_dir / name, mirror_dir / name)

    return generated


@torch.no_grad()
def evaluate_mobilenet_checkpoint(
    ckpt_path: Path,
    pairs_csv: Path,
    labeled_dir: Path,
    charts_dir: Path,
    web_eval_dir: Path | None = Path("web/public/evaluation"),
    report_path: Path = Path("ml/artifacts/training_report.json"),
    seed: int = 42,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = build_identity_splits(pairs_csv, seed=seed)
    test_df = splits["test"]
    queries, gallery = build_query_gallery_split(test_df, max_ids=0, seed=seed)

    needed = sorted(
        set(test_df["image1"])
        | set(test_df["image2"])
        | {q[0] for q in queries}
        | {g[0] for g in gallery}
    )
    cache_npz = report_path.parent / "cache_cuhk03_full.npz"
    if cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as npz:
            idx_map = {str(k): i for i, k in enumerate(npz["names"])}
            imgs_arr = npz["images"]
            image_cache = {n: imgs_arr[idx_map[n]] for n in needed if n in idx_map}
        missing = [n for n in needed if n not in image_cache]
        if missing:
            image_cache.update(preload_image_cache(missing, labeled_dir))
    else:
        image_cache = preload_image_cache(needed, labeled_dir)

    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt_data["model_state_dict"] if "model_state_dict" in ckpt_data else ckpt_data
    model = MobileNetV3ReIDNet(pretrained=False, num_classes=0).to(device)
    model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("id_classifier.")}, strict=True)
    model.eval()

    unique_names = sorted(set(test_df["image1"]) | set(test_df["image2"]))
    feat_map: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for s in range(0, len(unique_names), 128):
        bn = unique_names[s : s + 128]
        xs = torch.stack([_hwc_to_tensor(image_cache[n]) for n in bn]).to(device)
        _, e, g, p = model.encode_features(xs)
        for i, n in enumerate(bn):
            feat_map[n] = (e[i], g[i], p[i])

    im1 = test_df["image1"].tolist()
    im2 = test_df["image2"].tolist()
    lbl = test_df["label"].to_numpy(dtype=np.int64)
    e1 = torch.stack([feat_map[n][0] for n in im1])
    g1 = torch.stack([feat_map[n][1] for n in im1])
    p1 = torch.stack([feat_map[n][2] for n in im1])
    e2 = torch.stack([feat_map[n][0] for n in im2])
    g2 = torch.stack([feat_map[n][1] for n in im2])
    p2 = torch.stack([feat_map[n][2] for n in im2])

    logits_chunks = []
    for s in range(0, len(im1), 1024):
        logits_chunks.append(
            model.compare_embeddings(
                e1[s : s + 1024], e2[s : s + 1024], g1[s : s + 1024], g2[s : s + 1024], p1[s : s + 1024], p2[s : s + 1024]
            ).cpu()
        )
    logits = torch.cat(logits_chunks, dim=0)
    loss = float(F.cross_entropy(logits, torch.from_numpy(lbl.copy())).item())
    probs = F.softmax(logits, dim=1)[:, 1].numpy()
    cos_sims = (e1 * e2).sum(dim=1).cpu().numpy()

    baseline_050_metrics = compute_classification_metrics((probs >= 0.50).astype(np.int64), lbl, loss=loss)
    calibrated_photo_metrics = compute_classification_metrics(
        ((probs >= 0.72) & (cos_sims >= 0.25)).astype(np.int64), lbl, loss=loss
    )
    calibrated_video_metrics = compute_classification_metrics(
        ((probs >= 0.72) & (cos_sims >= 0.32)).astype(np.int64), lbl, loss=loss
    )
    roc_auc, pr_auc = _roc_and_pr_auc(probs, lbl)

    # Default test_metrics reflects active calibrated video production operating point
    test_metrics = dict(calibrated_video_metrics)
    test_metrics["roc_auc"] = roc_auc
    test_metrics["pr_auc"] = pr_auc
    retrieval_metrics = evaluate_retrieval_mobilenet(model, queries, gallery, image_cache, device)

    history: list[dict[str, Any]] = []
    existing_report: dict[str, Any] = {}
    if report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        history = existing_report.get("history", [])

    charts = save_evaluation_charts(
        history,
        calibrated_video_metrics,
        charts_dir,
        mirror_dir=web_eval_dir,
        cm_title="Unseen Test Confusion Matrix (Calibrated Video: p>=0.72, cos>=0.32)",
    )

    existing_report["test_metrics"] = test_metrics
    existing_report["calibrated_photo_metrics"] = calibrated_photo_metrics
    existing_report["calibrated_video_metrics"] = calibrated_video_metrics
    existing_report["baseline_050_metrics"] = baseline_050_metrics
    existing_report["operating_points"] = {
        "calibrated_photo": "prob >= 0.72 and cos >= 0.25",
        "calibrated_video": "prob >= 0.72 and cos >= 0.32",
        "baseline_050": "prob >= 0.50 (uncalibrated default softmax)",
    }
    existing_report["retrieval_metrics"] = retrieval_metrics
    existing_report["charts"] = charts
    report_path.write_text(json.dumps(existing_report, indent=2), encoding="utf-8")

    if web_eval_dir is not None:
        web_eval_dir.mkdir(parents=True, exist_ok=True)
        (web_eval_dir / "evaluation_report.json").write_text(json.dumps(existing_report, indent=2), encoding="utf-8")

    return {
        "test_metrics": test_metrics,
        "calibrated_photo_metrics": calibrated_photo_metrics,
        "calibrated_video_metrics": calibrated_video_metrics,
        "baseline_050_metrics": baseline_050_metrics,
        "retrieval_metrics": retrieval_metrics,
        "charts": charts,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Re-ID checkpoint on unseen test IDs")
    parser.add_argument("--ckpt", type=Path, default=Path("ml/artifacts/best_mobilenet_reid.pt"))
    parser.add_argument("--pairs-csv", type=Path, default=Path("archive/pairs.csv"))
    parser.add_argument("--labeled-dir", type=Path, default=Path("archive/archive/images_labeled"))
    parser.add_argument("--charts-dir", type=Path, default=Path("ml/artifacts/charts"))
    parser.add_argument("--web-eval-dir", type=Path, default=Path("web/public/evaluation"))
    parser.add_argument("--report-path", type=Path, default=Path("ml/artifacts/training_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = evaluate_mobilenet_checkpoint(
        ckpt_path=args.ckpt,
        pairs_csv=args.pairs_csv,
        labeled_dir=args.labeled_dir,
        charts_dir=args.charts_dir,
        web_eval_dir=args.web_eval_dir,
        report_path=args.report_path,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
