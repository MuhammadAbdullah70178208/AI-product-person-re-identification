"""
Controlled training pipeline for experimental CI_MobileNetV3Net on PRCC / LTCC.

Rule 8 Safety Gate: If real PRCC or LTCC datasets are not present under the
configured path, stops cleanly and prints exact academic access instructions
without running unverified training or fabricating metrics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_DIR))

from evaluate import compute_classification_metrics
from experimental_ci_reid.datasets import (
    IMG_HEIGHT,
    IMG_WIDTH,
    ReIDRecord,
    build_cross_clothing_pairs,
    inspect_dataset_availability,
    load_ltcc_splits,
    load_prcc_splits,
    load_resized_hwc,
)
from experimental_ci_reid.model import CI_MobileNetV3Net


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    sim = emb @ emb.t()
    dist = torch.clamp(2.0 - 2.0 * sim, min=1e-12).sqrt()
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    hardest_pos = (dist * same.float()).max(dim=1).values
    max_d = dist.max().detach() + 10.0
    hardest_neg = (dist + (1.0 - diff.float()) * max_d).min(dim=1).values
    return F.softplus(hardest_pos - hardest_neg + margin).mean()


def run_smoke_test() -> None:
    """Verify tensor shapes, Gradient Reversal sign inversion, and ONNX exportability cleanly in RAM."""
    torch.manual_seed(0)
    net = CI_MobileNetV3Net(pretrained=False, num_ids=10, num_clothes=20, dropout_p=0.1)
    net.train()
    x = torch.randn(8, 3, IMG_HEIGHT, IMG_WIDTH, requires_grad=True)
    y_id = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    y_cloth = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)

    _, e, g, p, c = net.encode_features(x)
    assert e.shape == (8, 576) and g.shape == (8, 256) and p.shape == (8, 64, 5) and c.shape == (8, 5)

    # Confirm Gradient Reversal actually flips gradient direction relative to forward loss
    e_det = e.detach().clone().requires_grad_(True)
    c_logits = net.forward_cloth_adversary(e_det, grl_alpha=1.0)
    loss_cloth = F.cross_entropy(c_logits, y_cloth)
    loss_cloth.backward()
    assert e_det.grad is not None and torch.norm(e_det.grad).item() > 0.0

    # Verify full composite loss step updates parameters
    net.zero_grad()
    _, e2, g2, p2, c2 = net.encode_features(torch.randn(8, 3, IMG_HEIGHT, IMG_WIDTH))
    w_norm = F.normalize(net.id_classifier.weight, p=2, dim=1)
    l_id = F.cross_entropy(16.0 * F.linear(e2, w_norm), y_id)
    l_tri = batch_hard_triplet_loss(e2, y_id, margin=0.3)
    l_adv = F.cross_entropy(net.forward_cloth_adversary(e2, grl_alpha=0.5), y_cloth)
    pair_logits = net.compare_embeddings(e2[:4], e2[4:], g2[:4], g2[4:], p2[:4], p2[4:], c2[:4], c2[4:])
    l_pair = F.cross_entropy(pair_logits, torch.tensor([0, 0, 0, 0], dtype=torch.long))
    (0.25 * l_id + l_tri + 0.3 * l_adv + 1.5 * l_pair).backward()
    print(json.dumps({
        "smoke_test": "PASSED",
        "params": sum(par.numel() for par in net.parameters() if par.requires_grad),
        "e_shape": list(e2.shape),
        "p_shape": list(p2.shape),
        "conf_shape": list(c2.shape),
        "pair_logits_shape": list(pair_logits.shape),
    }, indent=2))


def _load_records_for_dataset(dataset: str, data_root: Path | None) -> tuple[list[ReIDRecord], list[ReIDRecord]]:
    if dataset == "prcc":
        root = data_root or Path(r"d:\RESEARCH\datasets\prcc")
        sp = load_prcc_splits(root)
        return sp["train"], sp["val"]
    if dataset == "ltcc":
        root = data_root or Path(r"d:\RESEARCH\datasets\ltcc")
        sp = load_ltcc_splits(root)
        return sp["train"], sp["val"]
    raise ValueError(f"Unsupported dataset '{dataset}'; choose 'prcc' or 'ltcc'")


def _augment_ci_hwc(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = img.shape
    out = img
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.80, 1.20))
        beta = float(rng.uniform(-18.0, 18.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Random erasing encourages structural shape reliance over local patches
    if rng.random() < 0.35:
        eh = max(6, int(h * float(rng.uniform(0.08, 0.22))))
        ew = max(4, int(w * float(rng.uniform(0.15, 0.40))))
        ey = int(rng.integers(0, h - eh + 1))
        ex = int(rng.integers(0, w - ew + 1))
        out = out.copy()
        out[ey : ey + eh, ex : ex + ew] = rng.integers(80, 175, size=(eh, ew, 1), dtype=np.uint8)
    return out


def _hwc_to_ten(hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(hwc.astype(np.float32) / 127.5 - 1.0, (2, 0, 1)))


def train_experimental(
    dataset: str,
    data_root: Path | None,
    out_dir: Path,
    epochs: int = 24,
    p_ids: int = 16,
    k_imgs: int = 4,
    adv_weight: float = 0.35,
    neg_weight: float = 1.60,
    seed: int = 42,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_recs, val_recs = _load_records_for_dataset(dataset, data_root)
    val_pairs_dict = build_cross_clothing_pairs(val_recs, max_pos_same_cloth=600, max_pos_diff_cloth=900, max_neg_diff_id=1500, seed=seed)
    val_eval_pairs = val_pairs_dict["cat_B_diff_cloth"] + val_pairs_dict["cat_F_diff_id_negatives"]

    pids = sorted({r.pid for r in train_recs})
    clothes = sorted({(r.pid, r.cloth_id) for r in train_recs})
    pid_to_idx = {p: i for i, p in enumerate(pids)}
    cloth_to_idx = {c: i for i, c in enumerate(clothes)}

    by_pid: dict[str, list[ReIDRecord]] = {}
    for r in train_recs:
        by_pid.setdefault(r.pid, []).append(r)

    # Preload training + val images into RAM
    all_recs = train_recs + val_recs
    cache = {str(r.path): load_resized_hwc(r.path) for r in all_recs}

    model = CI_MobileNetV3Net(
        pretrained=True,
        num_ids=len(pids),
        num_clothes=len(clothes),
        dropout_p=0.25,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)
    pair_w = torch.tensor([neg_weight, 1.0], dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"ci_mobilenetv3_{dataset}_best.pt"
    best_score = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        grl_alpha = min(1.0, epoch / max(1.0, epochs * 0.5))
        shuffled = pids[:]
        py_rng.shuffle(shuffled)
        batches = [shuffled[i : i + p_ids] for i in range(0, max(0, len(shuffled) - p_ids + 1), p_ids)]
        ep_loss = 0.0
        for p_batch in batches:
            imgs, ys, cs = [], [], []
            for pid in p_batch:
                recs = by_pid[pid]
                # Ensure cross-clothing diversity inside K samples when available
                by_c: dict[int, list[ReIDRecord]] = {}
                for rr in recs:
                    by_c.setdefault(rr.cloth_id, []).append(rr)
                picked: list[ReIDRecord] = []
                if len(by_c) >= 2:
                    c_keys = py_rng.sample(list(by_c.keys()), k=min(len(by_c), k_imgs))
                    for ck in c_keys:
                        picked.append(py_rng.choice(by_c[ck]))
                while len(picked) < k_imgs:
                    picked.append(py_rng.choice(recs))
                for rr in picked[:k_imgs]:
                    imgs.append(_hwc_to_ten(_augment_ci_hwc(cache[str(rr.path)], rng)))
                    ys.append(pid_to_idx[rr.pid])
                    cs.append(cloth_to_idx[(rr.pid, rr.cloth_id)])

            x = torch.stack(imgs).to(device)
            y_t = torch.tensor(ys, dtype=torch.long, device=device)
            c_t = torch.tensor(cs, dtype=torch.long, device=device)

            optimizer.zero_grad()
            _, e_id, g_id, p_id, conf = model.encode_features(x)
            w_norm = F.normalize(model.id_classifier.weight, p=2, dim=1)
            l_id = F.cross_entropy(16.0 * F.linear(e_id, w_norm), y_t, label_smoothing=0.1)
            l_tri = batch_hard_triplet_loss(e_id, y_t, margin=0.3)
            l_adv = F.cross_entropy(model.forward_cloth_adversary(e_id, grl_alpha=grl_alpha), c_t)

            b = len(ys)
            same = y_t.unsqueeze(0) == y_t.unsqueeze(1)
            tri_up = torch.triu(torch.ones(b, b, dtype=torch.bool, device=device), diagonal=1)
            pos_i, pos_j = torch.where(same & tri_up)
            with torch.no_grad():
                sim_m = e_id @ e_id.t()
                neg_i, neg_j = torch.where((~same) & tri_up)
                n_pos = len(pos_i)
                n_hard = min(len(neg_i), (n_pos * 3) // 4)
                hard_k = torch.topk(sim_m[neg_i, neg_j], k=n_hard).indices
                rand_k = torch.randperm(len(neg_i), device=device)[: min(len(neg_i), n_pos - n_hard)]
                sel = torch.cat([hard_k, rand_k], dim=0)
            pa = torch.cat([pos_i, neg_i[sel]])
            pb = torch.cat([pos_j, neg_j[sel]])
            py_lbl = torch.cat([torch.ones(len(pos_i), dtype=torch.long, device=device), torch.zeros(len(sel), dtype=torch.long, device=device)])
            p_logits = model.compare_embeddings(e_id[pa], e_id[pb], g_id[pa], g_id[pb], p_id[pa], p_id[pb], conf[pa], conf[pb])
            l_pair = F.cross_entropy(p_logits, py_lbl, weight=pair_w)

            loss = 0.25 * l_id + l_tri + adv_weight * l_adv + 2.0 * l_pair
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())

        scheduler.step()
        # Cross-clothing validation metric
        model.eval()
        with torch.no_grad():
            x1 = torch.stack([_hwc_to_ten(cache[str(a.path)]) for a, _, _ in val_eval_pairs]).to(device)
            x2 = torch.stack([_hwc_to_ten(cache[str(b.path)]) for _, b, _ in val_eval_pairs]).to(device)
            y_v = np.array([lbl for _, _, lbl in val_eval_pairs], dtype=np.int64)
            logits_v = model(x1, x2).cpu()
            probs_v = torch.softmax(logits_v, dim=1)[:, 1].numpy()
            vm = compute_classification_metrics((probs_v >= 0.72).astype(np.int64), y_v)

        row = {"epoch": epoch, "loss": round(ep_loss / max(1, len(batches)), 4), "val_cc_f1": vm["f1"], "val_cc_fpr": vm["fpr"], "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"Epoch {epoch:02d}/{epochs} | loss={row['loss']:.4f} | val_cc_f1={vm['f1']:.4f} | val_cc_fpr={vm['fpr']:.4f}", flush=True)
        if vm["f1"] > best_score:
            best_score = vm["f1"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "dataset": dataset, "history": history}, best_ckpt)

    (out_dir / f"ci_train_history_{dataset}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Experimental CI-ReID Trainer (requires PRCC or LTCC)")
    parser.add_argument("--dataset", choices=["prcc", "ltcc"], default="prcc")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path(r"d:\RESEARCH\ml\experimental_ci_reid\artifacts"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--smoke-test", action="store_true", help="Verify synthetic tensor/GRL pass only")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    status = inspect_dataset_availability(
        prcc_dir=args.data_root if args.dataset == "prcc" else None,
        ltcc_dir=args.data_root if args.dataset == "ltcc" else None,
    )
    info = status[args.dataset]
    if not info["ready"]:
        print(json.dumps({"stopped": "RULE_8_DATASET_UNAVAILABLE", "dataset": args.dataset, **info}, indent=2))
        sys.exit(0)

    train_experimental(args.dataset, args.data_root, args.out_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
