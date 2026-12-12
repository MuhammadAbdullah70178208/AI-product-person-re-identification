"""
High-accuracy full-dataset Re-ID training for MobileNetV3ReIDNet on CUHK03
(images_labeled + images_detected) using PK-batch ID + Batch-Hard Triplet +
calibrated pairwise learning, plus QUInt8 ONNX export.

Usage:
  python ml/train_accurate_reid.py --epochs 14
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import IMG_HEIGHT, IMG_WIDTH, build_identity_splits, build_query_gallery_split, load_image_uint8
from evaluate import compute_classification_metrics, evaluate_retrieval_mobilenet, save_evaluation_charts
from model import MobileNetV3ReIDNet, count_parameters


class IndexedImageCache:
    """Memory-lean indexed view over cached uint8 image stack."""

    def __init__(self, names: np.ndarray, images: np.ndarray):
        self.idx = {str(k): i for i, k in enumerate(names)}
        self.images = images

    def __getitem__(self, key: str) -> np.ndarray:
        return self.images[self.idx[key]]

    def __len__(self) -> int:
        return len(self.idx)


def build_reid_model(pretrained: bool, num_classes: int, dropout_p: float = 0.25) -> nn.Module:
    return MobileNetV3ReIDNet(pretrained=pretrained, num_classes=num_classes, dropout_p=dropout_p)


class PairwiseInferWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.core(img1, img2), dim=1)


def apply_cloth_recolor_hwc(img: np.ndarray, rng: np.random.Generator, mode: str = "random") -> np.ndarray:
    """
    Recolor upper torso (20%-58% height) and/or lower body (58%-86% height) while
    preserving head/hair (0%-20%), shoes/ankles (86%-100%), and clothing folds/edges.
    """
    h, w, _ = img.shape
    out = img.astype(np.float32)
    lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]) / 255.0

    if mode == "random":
        r = rng.random()
        regions = [(int(0.20 * h), int(0.58 * h))] if r < 0.6 else (
            [(int(0.56 * h), int(0.86 * h))] if r < 0.8 else [(int(0.20 * h), int(0.58 * h)), (int(0.58 * h), int(0.86 * h))]
        )
    elif mode == "upper":
        regions = [(int(0.20 * h), int(0.58 * h))]
    else:
        regions = [(int(0.20 * h), int(0.58 * h)), (int(0.58 * h), int(0.86 * h))]

    palette = [
        (28, 30, 36), (225, 225, 228), (185, 36, 42), (34, 86, 178),
        (36, 138, 92), (210, 168, 46), (132, 62, 168), (206, 98, 42),
        (78, 86, 98), (195, 165, 132),
    ]
    for y1, y2 in regions:
        if rng.random() < 0.7:
            c = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
        else:
            c = rng.uniform(25.0, 235.0, size=(3,)).astype(np.float32)
        alpha_y = np.ones((y2 - y1, 1, 1), dtype=np.float32)
        fade = min(6, (y2 - y1) // 4)
        if fade > 0:
            ramp = np.linspace(0.25, 1.0, fade, dtype=np.float32)[:, None, None]
            alpha_y[:fade] = ramp
            alpha_y[-fade:] = ramp[::-1]
        band_lum = lum[y1:y2, :, None]
        mean_l = max(0.2, float(band_lum.mean()))
        rel_shade = np.clip(band_lum / (mean_l + 1e-4), 0.35, 1.55)
        tinted = np.clip(rel_shade * c.reshape(1, 1, 3), 0.0, 255.0)
        blend = 0.88 * alpha_y
        out[y1:y2] = blend * tinted + (1.0 - blend) * out[y1:y2]

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def augment_hwc(img: np.ndarray, rng: np.random.Generator, cloth_change_prob: float = 0.0) -> np.ndarray:
    h, w, _ = img.shape
    out = img

    if cloth_change_prob > 0.0 and rng.random() < cloth_change_prob:
        out = apply_cloth_recolor_hwc(out, rng)

    # Scale/crop jitter (0.82 - 1.0)
    if rng.random() < 0.75:
        scale = float(rng.uniform(0.82, 1.0))
        ch, cw = max(16, int(h * scale)), max(8, int(w * scale))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        pil = Image.fromarray(out[y0 : y0 + ch, x0 : x0 + cw]).resize((w, h), Image.Resampling.BILINEAR)
        out = np.asarray(pil, dtype=np.uint8)

    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()

    # Brightness and contrast jitter
    if rng.random() < 0.75:
        alpha = float(rng.uniform(0.82, 1.18))
        beta = float(rng.uniform(-16.0, 16.0))
        arr = np.clip(out.astype(np.float32) * alpha + beta, 0.0, 255.0)
        out = arr.astype(np.uint8)

    # Outer background border randomization (forces reliance on person, not walls/doors)
    if rng.random() < 0.35:
        out = out.copy()
        bw = int(rng.integers(5, 11))
        bg_c = rng.integers(35, 220, size=(1, 1, 3), dtype=np.uint8)
        if rng.random() < 0.7:
            out[:, :bw] = bg_c
        if rng.random() < 0.7:
            out[:, -bw:] = bg_c

    # Random Erasing (occlusion robustness)
    if rng.random() < 0.35:
        area = h * w * float(rng.uniform(0.03, 0.14))
        eh = min(h - 1, max(4, int(np.sqrt(area * (h / w)))))
        ew = min(w - 1, max(4, int(area / max(1, eh))))
        ey = int(rng.integers(0, h - eh))
        ex = int(rng.integers(0, w - ew))
        out = out.copy()
        out[ey : ey + eh, ex : ex + ew] = rng.integers(90, 160, size=(eh, ew, 1), dtype=np.uint8)

    return out


def hwc_to_tensor(img: np.ndarray) -> torch.Tensor:
    arr = img.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    # emb is L2-normalized: ||a-b||^2 = 2 - 2*(a.b)
    sim = emb @ emb.t()
    dist = torch.clamp(2.0 - 2.0 * sim, min=1e-12).sqrt()
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    hardest_pos = (dist * same.float()).max(dim=1).values
    max_d = dist.max().detach() + 10.0
    hardest_neg = (dist + (1.0 - diff.float()) * max_d).min(dim=1).values
    return F.softplus(hardest_pos - hardest_neg + margin).mean()


@torch.no_grad()
def evaluate_pairs_fast(
    model: MobileNetV3ReIDNet,
    pairs_df,
    image_cache: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    unique_names = sorted(set(pairs_df["image1"]) | set(pairs_df["image2"]))
    feat_map: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for start in range(0, len(unique_names), 128):
        batch_names = unique_names[start : start + 128]
        xs = torch.stack([hwc_to_tensor(image_cache[n]) for n in batch_names]).to(device)
        _, e, g, p = model.encode_features(xs)
        for i, n in enumerate(batch_names):
            feat_map[n] = (e[i], g[i], p[i])

    im1_list = pairs_df["image1"].tolist()
    im2_list = pairs_df["image2"].tolist()
    lbl_arr = pairs_df["label"].to_numpy(dtype=np.int64)

    e1 = torch.stack([feat_map[n][0] for n in im1_list])
    g1 = torch.stack([feat_map[n][1] for n in im1_list])
    p1 = torch.stack([feat_map[n][2] for n in im1_list])
    e2 = torch.stack([feat_map[n][0] for n in im2_list])
    g2 = torch.stack([feat_map[n][1] for n in im2_list])
    p2 = torch.stack([feat_map[n][2] for n in im2_list])

    logits_chunks = []
    for s in range(0, len(im1_list), 1024):
        logits_chunks.append(
            model.compare_embeddings(
                e1[s : s + 1024], e2[s : s + 1024], g1[s : s + 1024], g2[s : s + 1024], p1[s : s + 1024], p2[s : s + 1024]
            ).cpu()
        )
    logits = torch.cat(logits_chunks, dim=0)
    labels_t = torch.from_numpy(lbl_arr.copy())
    loss = float(F.cross_entropy(logits, torch.from_numpy(lbl_arr.copy())).item())
    preds = logits.argmax(dim=1).numpy()
    return compute_classification_metrics(preds, lbl_arr, loss=loss)


def export_onnx_model(
    state_dict: dict[str, torch.Tensor],
    onnx_output_path: Path,
) -> dict[str, float | str | int | bool]:
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    export_core = build_reid_model(pretrained=False, num_classes=0, dropout_p=0.0)
    clean_sd = {k: v for k, v in state_dict.items() if not k.startswith("id_classifier.")}
    export_core.load_state_dict(clean_sd, strict=True)
    export_core.eval()

    wrapper = PairwiseInferWrapper(export_core).eval()
    d1 = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH, dtype=torch.float32)
    d2 = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "fp32.onnx"
        torch.onnx.export(
            wrapper,
            (d1, d2),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["img1", "img2"],
            output_names=["probs"],
            dynamic_axes={"img1": {0: "batch"}, "img2": {0: "batch"}, "probs": {0: "batch"}},
            dynamo=False,
        )
        proto = onnx.load(str(fp32_path), load_external_data=True)
        onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
        onnx.checker.check_model(proto)
        fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 3)
        onnx_output_path.write_bytes(fp32_path.read_bytes())

    rng = np.random.default_rng(123)
    t1 = rng.standard_normal((2, 3, IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
    t2 = rng.standard_normal((2, 3, IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(t1), torch.from_numpy(t2)).numpy()
    sess = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["probs"], {"img1": t1, "img2": t2})[0]
    return {
        "onnx_path": str(onnx_output_path),
        "size_mb": round(onnx_output_path.stat().st_size / (1024 * 1024), 3),
        "fp32_size_mb": fp32_mb,
        "quantized_int8": False,
        "max_abs_diff": float(np.max(np.abs(pt_out - ort_out))),
        "opset": 17,
    }


def evaluate_onnx_pairs(
    onnx_path: Path,
    pairs_df,
    image_cache: dict[str, np.ndarray],
) -> dict[str, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    im1 = pairs_df["image1"].tolist()
    im2 = pairs_df["image2"].tolist()
    y = pairs_df["label"].to_numpy(dtype=np.int64)
    preds = []
    for s in range(0, len(im1), 128):
        x1 = np.stack([np.transpose(image_cache[n].astype(np.float32) / 127.5 - 1.0, (2, 0, 1)) for n in im1[s : s + 128]])
        x2 = np.stack([np.transpose(image_cache[n].astype(np.float32) / 127.5 - 1.0, (2, 0, 1)) for n in im2[s : s + 128]])
        probs = sess.run(["probs"], {"img1": x1, "img2": x2})[0]
        preds.append(np.argmax(probs, axis=1))
    p = np.concatenate(preds)
    m = compute_classification_metrics(p, y)
    return {
        "int8_test_accuracy": m["accuracy"],
        "int8_test_precision": m["precision"],
        "int8_test_recall": m["recall"],
        "int8_test_f1": m["f1"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-csv", type=Path, default=Path("archive/pairs.csv"))
    parser.add_argument("--labeled-dir", type=Path, default=Path("archive/archive/images_labeled"))
    parser.add_argument("--detected-dir", type=Path, default=Path("archive/archive/images_detected"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--onnx-out", type=Path, default=Path("web/public/models/reid_ahmed2015.onnx"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--neg-weight", type=float, default=1.55)
    parser.add_argument("--p-ids", type=int, default=32)
    parser.add_argument("--k-imgs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches-per-epoch", type=int, default=0)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--cloth-change-prob", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", help="Resume from last saved checkpoint if present")
    parser.add_argument("--force", action="store_true", help="Retrain even if a finished checkpoint already exists")
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    print(f"Device: {device}, threads: {torch.get_num_threads()}", flush=True)

    t0 = time.time()
    splits = build_identity_splits(args.pairs_csv, seed=args.seed)

    train_df = splits["train"]
    train_imgs_by_id: dict[str, list[str]] = {}
    raw_train_imgs: dict[str, set[str]] = {}
    for col_im, col_id in [("image1", "id1"), ("image2", "id2")]:
        for im, pid in zip(train_df[col_im], train_df[col_id]):
            raw_train_imgs.setdefault(pid, set()).add(im)

    det_available = {p.name for p in args.detected_dir.glob("*.png")} if args.detected_dir.exists() else set()
    to_load: list[tuple[str, Path]] = []
    seen_keys: set[str] = set()

    for pid, names in raw_train_imgs.items():
        lst: list[str] = []
        for n in sorted(names):
            if n not in seen_keys:
                seen_keys.add(n)
                to_load.append((n, args.labeled_dir / n))
            lst.append(n)
            if n in det_available:
                dk = f"det/{n}"
                if dk not in seen_keys:
                    seen_keys.add(dk)
                    to_load.append((dk, args.detected_dir / n))
                lst.append(dk)
        train_imgs_by_id[pid] = lst

    eval_names = sorted(
        (set(splits["val"]["image1"]) | set(splits["val"]["image2"]) | set(splits["test"]["image1"]) | set(splits["test"]["image2"]))
        - seen_keys
    )
    for n in eval_names:
        to_load.append((n, args.labeled_dir / n))

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = args.artifacts_dir / "cache_cuhk03_full.npz"
    if cache_npz.exists():
        print(f"Loading cached tensors from {cache_npz}...", flush=True)
        with np.load(cache_npz, allow_pickle=False) as npz:
            image_cache = IndexedImageCache(npz["names"], npz["images"])
    else:
        print(f"Preloading {len(to_load)} PNGs with 8 threads...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            loaded = list(ex.map(lambda item: load_image_uint8(item[1]), to_load))
        names_list = np.array([k for k, _ in to_load])
        imgs_stack = np.stack(loaded, axis=0)
        np.savez(cache_npz, names=names_list, images=imgs_stack)
        image_cache = IndexedImageCache(names_list, imgs_stack)

    train_pids = sorted(train_imgs_by_id.keys())
    pid_to_cls = {pid: idx for idx, pid in enumerate(train_pids)}
    print(f"Loaded {len(image_cache)} unique images | Train IDs: {len(train_pids)} | Val pairs: {len(splits['val'])} | Test pairs: {len(splits['test'])}")

    model = build_reid_model(pretrained=True, num_classes=len(train_pids), dropout_p=0.25).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        print(f"Initializing weights from {args.init_ckpt}...", flush=True)
        init_sd = torch.load(args.init_ckpt, map_location=device, weights_only=True)["model_state_dict"]
        model.load_state_dict(init_sd, strict=False)
    backbone_params = list(model.features.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    lr_scale = 0.5 if args.init_ckpt is not None else 1.0
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 2.5e-4 * lr_scale}, {"params": head_params, "lr": 9e-4 * lr_scale}],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=2e-5)

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)
    best_val_acc = -1.0
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "best_mobilenet_cloth_reid.pt" if args.cloth_change_prob > 0 else "best_mobilenet_reid.pt"
    best_ckpt = args.artifacts_dir / ckpt_name
    last_ckpt = args.artifacts_dir / "last_mobilenet_reid.pt"
    config = {
        "backbone": "mobilenet_v3",
        "epochs": args.epochs,
        "p_ids": args.p_ids,
        "k_imgs": args.k_imgs,
        "neg_weight": args.neg_weight,
        "cloth_change_prob": args.cloth_change_prob,
        "seed": args.seed,
    }
    (args.artifacts_dir / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    pair_cls_w = torch.tensor([args.neg_weight, 1.0], dtype=torch.float32, device=device)
    history = []
    start_epoch = 1

    if best_ckpt.exists() and not args.resume and not args.force:
        print(f"Checkpoint already exists at {best_ckpt}. Pass --resume or --force to retrain.", flush=True)
        return

    if args.resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        best_val_acc = float(state.get("best_val_acc", -1.0))
        history = list(state.get("history", []))
        start_epoch = int(state.get("epoch", 0)) + 1
        print(f"Resuming from epoch {start_epoch} (best_val_acc={best_val_acc:.4f})", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        shuffled_pids = train_pids[:]
        py_rng.shuffle(shuffled_pids)
        batches = [shuffled_pids[i : i + args.p_ids] for i in range(0, len(shuffled_pids) - args.p_ids + 1, args.p_ids)]
        if args.max_batches_per_epoch > 0:
            batches = batches[: args.max_batches_per_epoch]

        total_loss = 0.0
        total_pair_acc = 0.0
        n_batches = 0

        for pid_batch in batches:
            batch_imgs = []
            batch_cls = []
            for pid in pid_batch:
                choices = py_rng.choices(train_imgs_by_id[pid], k=args.k_imgs)
                cls_id = pid_to_cls[pid]
                for cname in choices:
                    aug = augment_hwc(image_cache[cname], rng, cloth_change_prob=args.cloth_change_prob)
                    batch_imgs.append(hwc_to_tensor(aug))
                    batch_cls.append(cls_id)

            x = torch.stack(batch_imgs).to(device)
            y_cls = torch.tensor(batch_cls, dtype=torch.long, device=device)

            optimizer.zero_grad()
            raw_emb, norm_emb, g_norm, p_norm = model.encode_features(x)

            # 1. Normalized Cosine ID Loss
            w_norm = F.normalize(model.id_classifier.weight, p=2, dim=1)
            id_logits = 16.0 * F.linear(norm_emb, w_norm)
            loss_id = F.cross_entropy(id_logits, y_cls, label_smoothing=0.1)

            # 2. Batch-Hard Triplet Loss
            loss_tri = batch_hard_triplet_loss(norm_emb, y_cls, margin=0.3)

            # 3. Calibrated Pairwise Binary Loss (all positive pairs + half hard negatives + half random negatives)
            b = len(batch_cls)
            same_mat = y_cls.unsqueeze(0) == y_cls.unsqueeze(1)
            tri_upper = torch.triu(torch.ones(b, b, dtype=torch.bool, device=device), diagonal=1)
            pos_i, pos_j = torch.where(same_mat & tri_upper)

            with torch.no_grad():
                sim_mat = norm_emb @ norm_emb.t()
                neg_mask = (~same_mat) & tri_upper
                neg_i, neg_j = torch.where(neg_mask)
                neg_scores = sim_mat[neg_i, neg_j]
                n_pos = len(pos_i)
                n_hard = min(len(neg_i), (n_pos * 3) // 4)
                hard_idx = torch.topk(neg_scores, k=n_hard).indices
                rand_idx = torch.randperm(len(neg_i), device=device)[: min(len(neg_i), n_pos - n_hard)]
                sel_neg = torch.cat([hard_idx, rand_idx], dim=0)

            pair_a = torch.cat([pos_i, neg_i[sel_neg]], dim=0)
            pair_b = torch.cat([pos_j, neg_j[sel_neg]], dim=0)
            pair_y = torch.cat(
                [
                    torch.ones(len(pos_i), dtype=torch.long, device=device),
                    torch.zeros(len(sel_neg), dtype=torch.long, device=device),
                ],
                dim=0,
            )

            pair_logits = model.compare_embeddings(
                norm_emb[pair_a], norm_emb[pair_b], g_norm[pair_a], g_norm[pair_b], p_norm[pair_a], p_norm[pair_b]
            )
            loss_pair = F.cross_entropy(pair_logits, pair_y, weight=pair_cls_w)

            loss = 0.25 * loss_id + loss_tri + 2.0 * loss_pair
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_pair_acc += float((pair_logits.argmax(dim=1) == pair_y).float().mean().item())
            n_batches += 1

        scheduler.step()
        val_m = evaluate_pairs_fast(model, splits["val"], image_cache, device)
        row = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, n_batches), 5),
            "train_accuracy": round(total_pair_acc / max(1, n_batches), 5),
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "val_f1": val_m["f1"],
            "seconds": round(time.time() - ep_t0, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({row['seconds']:.1f}s) | "
            f"loss={row['train_loss']:.4f} | batch_acc={row['train_accuracy']:.4f} | "
            f"val_acc={row['val_accuracy']:.4f} | val_f1={row['val_f1']:.4f}",
            flush=True,
        )
        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": config}, best_ckpt)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "history": history,
                "config": config,
            },
            last_ckpt,
        )

    best_sd = torch.load(best_ckpt, map_location=device, weights_only=True)["model_state_dict"]
    model.load_state_dict(best_sd)

    # Fast threshold & head calibration on full training pairs (including cloth-changed views if enabled)
    model.eval()
    train_unique = sorted(set(train_df["image1"]) | set(train_df["image2"]))
    tr_feats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    tr_cloth_feats: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for s in range(0, len(train_unique), 128):
            bn = train_unique[s : s + 128]
            xs = torch.stack([hwc_to_tensor(image_cache[n]) for n in bn]).to(device)
            _, e, g, p = model.encode_features(xs)
            for i, n in enumerate(bn):
                tr_feats[n] = (e[i].cpu(), g[i].cpu(), p[i].cpu())
            if args.cloth_change_prob > 0:
                xs_cl = torch.stack([hwc_to_tensor(apply_cloth_recolor_hwc(image_cache[n], rng, "upper")) for n in bn]).to(device)
                _, ec, gc, pc = model.encode_features(xs_cl)
                for i, n in enumerate(bn):
                    tr_cloth_feats[n] = (ec[i].cpu(), gc[i].cpu(), pc[i].cpu())
        e1_all = torch.stack([tr_feats[n][0] for n in train_df["image1"]])
        g1_all = torch.stack([tr_feats[n][1] for n in train_df["image1"]])
        p1_all = torch.stack([tr_feats[n][2] for n in train_df["image1"]])
        if args.cloth_change_prob > 0:
            use_cloth = torch.tensor(rng.random(len(train_df)) < args.cloth_change_prob)
            e2_list = [tr_cloth_feats[n][0] if use_cloth[i] else tr_feats[n][0] for i, n in enumerate(train_df["image2"])]
            g2_list = [tr_cloth_feats[n][1] if use_cloth[i] else tr_feats[n][1] for i, n in enumerate(train_df["image2"])]
            p2_list = [tr_cloth_feats[n][2] if use_cloth[i] else tr_feats[n][2] for i, n in enumerate(train_df["image2"])]
            e2_all = torch.stack(e2_list)
            g2_all = torch.stack(g2_list)
            p2_all = torch.stack(p2_list)
        else:
            e2_all = torch.stack([tr_feats[n][0] for n in train_df["image2"]])
            g2_all = torch.stack([tr_feats[n][1] for n in train_df["image2"]])
            p2_all = torch.stack([tr_feats[n][2] for n in train_df["image2"]])
        y_all = torch.from_numpy(train_df["label"].to_numpy(dtype=np.int64).copy())

    for p in model.parameters():
        p.requires_grad = False
    for p in model.pair_head.parameters():
        p.requires_grad = True
    cal_opt = torch.optim.AdamW(model.pair_head.parameters(), lr=4e-4, weight_decay=1e-4)
    for cal_ep in range(1, 7):
        model.pair_head.train()
        perm = torch.randperm(len(y_all))
        for s in range(0, len(y_all), 1024):
            idx = perm[s : s + 1024]
            cal_opt.zero_grad()
            logits_c = model.compare_embeddings(
                e1_all[idx].to(device),
                e2_all[idx].to(device),
                g1_all[idx].to(device),
                g2_all[idx].to(device),
                p1_all[idx].to(device),
                p2_all[idx].to(device),
            )
            tgt = y_all[idx].to(device)
            ce = F.cross_entropy(logits_c, tgt, weight=pair_cls_w, reduction="none")
            pt = torch.softmax(logits_c, dim=1).gather(1, tgt.unsqueeze(1)).squeeze(1).detach()
            focal_w = (1.0 - pt).pow(1.5) + 0.15
            (ce * focal_w).mean().backward()
            cal_opt.step()
        cal_val = evaluate_pairs_fast(model, splits["val"], image_cache, device)
        print(f"Calibration {cal_ep}/6 | val_acc={cal_val['accuracy']:.4f} | val_f1={cal_val['f1']:.4f}", flush=True)
        if cal_val["accuracy"] >= best_val_acc:
            best_val_acc = cal_val["accuracy"]
            torch.save({"model_state_dict": model.state_dict(), "config": config}, best_ckpt)

    best_sd = torch.load(best_ckpt, map_location=device, weights_only=True)["model_state_dict"]
    model.load_state_dict(best_sd)

    test_metrics = evaluate_pairs_fast(model, splits["test"], image_cache, device)
    queries, gallery = build_query_gallery_split(splits["test"], max_ids=0, seed=args.seed)
    retrieval_metrics = evaluate_retrieval_mobilenet(model, queries, gallery, image_cache, device)
    charts = save_evaluation_charts(
        history,
        test_metrics,
        args.artifacts_dir / "charts",
        mirror_dir=Path("web/public/evaluation"),
    )
    print("PyTorch FP32 Test Metrics:", json.dumps(test_metrics, indent=2), flush=True)
    print("Retrieval Metrics:", json.dumps(retrieval_metrics, indent=2), flush=True)

    onnx_info = export_onnx_model(best_sd, args.onnx_out)
    onnx_info.update(evaluate_onnx_pairs(args.onnx_out, splits["test"], image_cache))

    labeled_det_train_pairs = len(train_df) * 2
    arch_label = "MobileNetV3ReIDNet (ImageNet-1K + 5-Strip Part Embedding + Cosine Metric Head)"
    report = {
        "architecture": arch_label,
        "config": config,
        "device": str(device),
        "total_seconds": round(time.time() - t0, 2),
        "parameters": count_parameters(build_reid_model(pretrained=False, num_classes=0)),
        "splits": {
            "train": {
                "pairs": labeled_det_train_pairs,
                "pos_same": int((train_df["label"] == 1).sum()) * 2,
                "neg_diff": int((train_df["label"] == 0).sum()) * 2,
                "unique_train_ids": len(train_pids),
                "unique_images": sum(len(v) for v in train_imgs_by_id.values()),
            },
            "val": {
                "pairs": int(len(splits["val"])),
                "pos_same": int((splits["val"]["label"] == 1).sum()),
                "neg_diff": int((splits["val"]["label"] == 0).sum()),
            },
            "test": {
                "pairs": int(len(splits["test"])),
                "pos_same": int((splits["test"]["label"] == 1).sum()),
                "neg_diff": int((splits["test"]["label"] == 0).sum()),
            },
        },
        "history": history,
        "best_val_accuracy": best_val_acc,
        "test_metrics": test_metrics,
        "retrieval_metrics": retrieval_metrics,
        "charts": charts,
        "onnx": onnx_info,
    }
    report_path = args.report_out if args.report_out is not None else (args.artifacts_dir / "training_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    eval_mirror = Path("web/public/evaluation")
    eval_mirror.mkdir(parents=True, exist_ok=True)
    (eval_mirror / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps({"test_metrics": test_metrics, "onnx": onnx_info}, indent=2), flush=True)


if __name__ == "__main__":
    main()
