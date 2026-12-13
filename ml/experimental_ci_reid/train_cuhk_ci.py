"""
Controlled Experimental CI-ReID Fine-Tuning & Evaluation on Local CUHK03
using Synthetic Cross-Color Views + Same-Color Hard Negatives + CAL Debiasing.

Strict Safeguards:
- Warm-starts from production best_mobilenet_reid.pt WITHOUT ever modifying it.
- Saves experimental checkpoints & ONNX strictly under ml/experimental_ci_reid/artifacts/.
- Evaluates BOTH clean unseen CUHK03, cloth-recolored CUHK03, lighting, occlusion,
  hard negatives, and real test_samples/photos (teal vs red jacket) identically vs baseline.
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
from PIL import Image

ML_DIR = Path(__file__).resolve().parent.parent
ROOT = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

from dataset import build_identity_splits, build_query_gallery_split, preload_image_cache
from evaluate import _roc_and_pr_auc, _score_cmc_and_map, compute_classification_metrics
from model import MobileNetV3ReIDNet
from experimental_ci_reid.model import CI_MobileNetV3Net
from experimental_ci_reid.export_ci_onnx import export_experimental_onnx

CLOTH_PALETTE = [
    (28, 30, 36),
    (225, 225, 228),
    (185, 36, 42),
    (34, 86, 178),
    (36, 138, 92),
    (210, 168, 46),
    (132, 62, 168),
    (206, 98, 42),
    (78, 86, 98),
    (195, 165, 132),
]


def recolor_clothes_palette(img: np.ndarray, palette_idx: int, rng: np.random.Generator, region: str = "random") -> np.ndarray:
    """Recolor torso and/or lower-body clothing using deterministic palette ID for CAL training."""
    h, _, _ = img.shape
    out = img.astype(np.float32)
    lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]) / 255.0

    if region == "random":
        r = rng.random()
        regions = (
            [(int(0.20 * h), int(0.58 * h))]
            if r < 0.55
            else ([(int(0.58 * h), int(0.86 * h))] if r < 0.75 else [(int(0.20 * h), int(0.58 * h)), (int(0.58 * h), int(0.86 * h))])
        )
    elif region == "both":
        regions = [(int(0.20 * h), int(0.58 * h)), (int(0.58 * h), int(0.86 * h))]
    else:
        regions = [(int(0.20 * h), int(0.58 * h))]

    c = np.array(CLOTH_PALETTE[palette_idx % len(CLOTH_PALETTE)], dtype=np.float32)
    for y1, y2 in regions:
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
        blend = 0.90 * alpha_y
        out[y1:y2] = blend * tinted + (1.0 - blend) * out[y1:y2]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def augment_ci_img(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w, _ = img.shape
    out = img
    if rng.random() < 0.7:
        scale = float(rng.uniform(0.84, 1.0))
        ch, cw = max(16, int(h * scale)), max(8, int(w * scale))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        out = np.asarray(Image.fromarray(out[y0 : y0 + ch, x0 : x0 + cw]).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.75, 1.22))
        beta = float(rng.uniform(-18.0, 18.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        eh = max(6, int(h * float(rng.uniform(0.05, 0.16))))
        ew = max(4, int(w * float(rng.uniform(0.15, 0.38))))
        ey = int(rng.integers(0, h - eh + 1))
        ex = int(rng.integers(0, w - ew + 1))
        out = out.copy()
        out[ey : ey + eh, ex : ex + ew] = rng.integers(85, 165, size=(eh, ew, 1), dtype=np.uint8)
    return out


def hwc_to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(img.astype(np.float32) / 127.5 - 1.0, (2, 0, 1)))


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.32) -> torch.Tensor:
    sim = emb @ emb.t()
    dist = torch.clamp(2.0 - 2.0 * sim, min=1e-12).sqrt()
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    hardest_pos = (dist * same.float()).max(dim=1).values
    max_d = dist.max().detach() + 10.0
    hardest_neg = (dist + (1.0 - diff.float()) * max_d).min(dim=1).values
    return F.softplus(hardest_pos - hardest_neg + margin).mean()


def warm_start_from_production(ci_model: CI_MobileNetV3Net, base_ckpt: Path) -> None:
    """Safely load pretrained MobileNetV3ReIDNet parameters into CI_MobileNetV3Net without mutating source."""
    sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    base_sd = sd["model_state_dict"] if "model_state_dict" in sd else sd
    ci_sd = ci_model.state_dict()

    for k, v in base_sd.items():
        if k in ci_sd and ci_sd[k].shape == v.shape:
            ci_sd[k].copy_(v)
        elif k == "pair_head.1.weight" and "pair_head.1.weight" in ci_sd:
            # Copy 582 columns [sq_diff(576), cos_g(1), cos_p(5)] into 584-col input; init 2 new cols small
            ci_sd[k][:, : v.shape[1]].copy_(v)
            ci_sd[k][:, v.shape[1] :].zero_()
    ci_model.load_state_dict(ci_sd, strict=True)


@torch.no_grad()
def encode_dict(model, is_ci: bool, img_dict: dict[str, np.ndarray], device: torch.device) -> dict:
    model.eval()
    names = sorted(img_dict.keys())
    out = {}
    for s in range(0, len(names), 128):
        bn = names[s : s + 128]
        xs = torch.stack([hwc_to_tensor(img_dict[n]) for n in bn]).to(device)
        res = model.encode_features(xs)
        for i, n in enumerate(bn):
            out[n] = tuple(t[i].cpu() for t in res[1:])  # (e, g, p) or (e, g, p, c)
    return out


@torch.no_grad()
def score_pair_lists(model, is_ci: bool, im1: list[str], im2: list[str], f1: dict, f2: dict, device: torch.device):
    model.eval()
    probs, coses = [], []
    for s in range(0, len(im1), 1024):
        b1 = im1[s : s + 1024]
        b2 = im2[s : s + 1024]
        e1 = torch.stack([f1[n][0] for n in b1]).to(device)
        g1 = torch.stack([f1[n][1] for n in b1]).to(device)
        p1 = torch.stack([f1[n][2] for n in b1]).to(device)
        e2 = torch.stack([f2[n][0] for n in b2]).to(device)
        g2 = torch.stack([f2[n][1] for n in b2]).to(device)
        p2 = torch.stack([f2[n][2] for n in b2]).to(device)
        if is_ci:
            c1 = torch.stack([f1[n][3] for n in b1]).to(device)
            c2 = torch.stack([f2[n][3] for n in b2]).to(device)
            logits = model.compare_embeddings(e1, e2, g1, g2, p1, p2, c1, c2)
        else:
            logits = model.compare_embeddings(e1, e2, g1, g2, p1, p2)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        coses.append((e1 * e2).sum(dim=1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(coses)


def evaluate_full_6cat(model, is_ci: bool, test_df, queries, gallery, orig_cache, cloth_cache, low_cache, occ_cache, device: torch.device) -> dict:
    f_orig = encode_dict(model, is_ci, orig_cache, device)
    f_cloth = encode_dict(model, is_ci, cloth_cache, device)
    f_low = encode_dict(model, is_ci, low_cache, device)
    f_occ = encode_dict(model, is_ci, occ_cache, device)

    im1 = test_df["image1"].tolist()
    im2 = test_df["image2"].tolist()
    lbl = test_df["label"].to_numpy(dtype=np.int64)

    def _metrics(p, c):
        roc, pr_auc = _roc_and_pr_auc(p, lbl)
        return {
            "cal_video_072_032": compute_classification_metrics(((p >= 0.72) & (c >= 0.32)).astype(np.int64), lbl),
            "cal_photo_072_025": compute_classification_metrics(((p >= 0.72) & (c >= 0.25)).astype(np.int64), lbl),
            "baseline_050": compute_classification_metrics((p >= 0.50).astype(np.int64), lbl),
            "roc_auc": roc,
            "pr_auc": pr_auc,
        }

    p_a, c_a = score_pair_lists(model, is_ci, im1, im2, f_orig, f_orig, device)
    p_b, c_b = score_pair_lists(model, is_ci, im1, im2, f_orig, f_cloth, device)
    p_d, c_d = score_pair_lists(model, is_ci, im1, im2, f_orig, f_low, device)
    p_e, c_e = score_pair_lists(model, is_ci, im1, im2, f_orig, f_occ, device)

    # Hardest 20% negatives in Cat A
    neg_idx = np.where(lbl == 0)[0]
    hard_ord = neg_idx[np.argsort(-c_a[neg_idx])[: max(1, len(neg_idx) // 5)]]
    cat_f = {
        "samples": int(len(hard_ord)),
        "fpr_050": round(float((p_a[hard_ord] >= 0.50).mean()), 4),
        "fpr_cal_video": round(float(((p_a[hard_ord] >= 0.72) & (c_a[hard_ord] >= 0.32)).mean()), 4),
    }

    qe = torch.stack([f_orig[q[0]][0] for q in queries]).numpy()
    ge_o = torch.stack([f_orig[g[0]][0] for g in gallery]).numpy()
    ge_c = torch.stack([f_cloth[g[0]][0] for g in gallery]).numpy()
    ret_o = _score_cmc_and_map(qe @ ge_o.T, [q[1] for q in queries], [g[1] for g in gallery])
    ret_c = _score_cmc_and_map(qe @ ge_c.T, [q[1] for q in queries], [g[1] for g in gallery])

    # Real sample photos in test_samples/photos/
    photos = ROOT / "test_samples/photos"
    real_pairs = [
        ("same_teal_angle2", "target_teal_jacket_in_video.jpg", "target_teal_jacket_angle2.jpg"),
        ("same_teal_side", "target_teal_jacket_in_video.jpg", "target_teal_jacket_side_angle.jpg"),
        ("same_person_diff_cloth_red", "target_teal_jacket_in_video.jpg", "target_same_person_red_jacket_side_angle.jpg"),
        ("diff_navy_bystander", "target_teal_jacket_in_video.jpg", "other_person_navy_jacket_in_video.jpg"),
        ("cuhk_diff_1", "diff_1_personA_1_327_2_10.png", "diff_1_personB_1_328_1_01.png"),
        ("cuhk_diff_2", "diff_2_personA_1_542_2_10.png", "diff_2_personB_1_543_1_01.png"),
        ("cuhk_same_2", "same_2_camA_1_136_1_05.png", "same_2_camB_1_136_2_06.png"),
    ]
    real_imgs = {fn: np.asarray(Image.open(photos / fn).convert("RGB").resize((60, 160), Image.Resampling.BILINEAR), dtype=np.uint8) for _, a, b in real_pairs for fn in (a, b)}
    f_real = encode_dict(model, is_ci, real_imgs, device)
    real_out = []
    for tag, a, b in real_pairs:
        pr, cs = score_pair_lists(model, is_ci, [a], [b], f_real, f_real, device)
        real_out.append({"pair": tag, "prob": round(float(pr[0]), 4), "cos": round(float(cs[0]), 4)})

    return {
        "cat_A_same_cloth": _metrics(p_a, c_a),
        "cat_B_cloth_recolor": _metrics(p_b, c_b),
        "cat_D_low_light": _metrics(p_d, c_d),
        "cat_E_torso_occlusion": _metrics(p_e, c_e),
        "cat_F_hard_negatives": cat_f,
        "retrieval_cosine_same_cloth": ret_o,
        "retrieval_cosine_cloth_recolor": ret_c,
        "real_sample_photos": real_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--p-ids", type=int, default=24)
    parser.add_argument("--k-imgs", type=int, default=4)
    parser.add_argument("--neg-weight", type=float, default=1.90)
    parser.add_argument("--adv-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = build_identity_splits(ROOT / "archive/pairs.csv", seed=args.seed)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    queries, gallery = build_query_gallery_split(test_df, max_ids=0, seed=args.seed)

    train_imgs_by_id: dict[str, list[str]] = {}
    for col_im, col_id in [("image1", "id1"), ("image2", "id2")]:
        for im, pid in zip(train_df[col_im], train_df[col_id]):
            train_imgs_by_id.setdefault(str(pid), []).append(str(im))
    train_imgs_by_id = {k: sorted(set(v)) for k, v in train_imgs_by_id.items()}
    train_pids = sorted(train_imgs_by_id.keys())
    pid_to_cls = {p: i for i, p in enumerate(train_pids)}

    # Load full CUHK03 NPZ cache
    cache_npz = ROOT / "ml/artifacts/cache_cuhk03_full.npz"
    with np.load(cache_npz, allow_pickle=False) as npz:
        names_arr, imgs_arr = npz["names"], npz["images"]
        image_cache = {str(k): imgs_arr[i] for i, k in enumerate(names_arr)}

    train_imgs_by_id = {
        pid: [im for im in ims if im in image_cache]
        for pid, ims in train_imgs_by_id.items()
    }
    train_imgs_by_id = {pid: ims for pid, ims in train_imgs_by_id.items() if ims}
    train_pids = sorted(train_imgs_by_id.keys())
    pid_to_cls = {p: i for i, p in enumerate(train_pids)}

    base_ckpt = ROOT / "ml/artifacts/best_mobilenet_reid.pt"
    ci_model = CI_MobileNetV3Net(
        pretrained=False,
        num_ids=len(train_pids),
        num_clothes=len(CLOTH_PALETTE) + 1,  # 0=original, 1..10=recolored palettes
        dropout_p=0.25,
    ).to(device)
    warm_start_from_production(ci_model, base_ckpt)

    # Differential LR: gentle adaptation of backbone, faster learning on new contour stem, strip conf & CAL head
    slow_params = list(ci_model.features.parameters())
    fast_params = [p for n, p in ci_model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(
        [{"params": slow_params, "lr": 1.2e-4}, {"params": fast_params, "lr": 5.0e-4}],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1.5e-5)
    pair_w = torch.tensor([args.neg_weight, 1.0], dtype=torch.float32, device=device)

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)
    eval_rng = np.random.default_rng(777)

    # Prebuild validation original + cloth-recolored caches (strictly identity-disjoint validation IDs)
    val_unique = sorted(set(val_df["image1"]) | set(val_df["image2"]))
    val_orig = {n: image_cache[n] for n in val_unique}
    val_cloth = {n: recolor_clothes_palette(image_cache[n], int(eval_rng.integers(0, len(CLOTH_PALETTE))), eval_rng, "both") for n in val_unique}
    val_im1, val_im2 = val_df["image1"].tolist(), val_df["image2"].tolist()
    val_y = val_df["label"].to_numpy(dtype=np.int64)

    out_dir = ROOT / "ml/experimental_ci_reid/artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "ci_cuhk03_best.pt"
    best_score = -1.0
    history = []

    print(f"Starting CUHK03 CI-ReID warm-start training on {device} ({args.epochs} epochs)...", flush=True)
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        ci_model.train()
        grl_alpha = min(1.0, ep / max(1.0, args.epochs * 0.6))
        shuf = train_pids[:]
        py_rng.shuffle(shuf)
        batches = [shuf[i : i + args.p_ids] for i in range(0, len(shuf) - args.p_ids + 1, args.p_ids)]

        tot_loss = 0.0
        for p_batch in batches:
            imgs, y_ids, y_cloths = [], [], []
            # Pick shared decoy palette indices per batch so DIFFERENT people wear IDENTICAL recolored clothes (hard neg!)
            decoy_pal_a = int(rng.integers(0, len(CLOTH_PALETTE)))
            decoy_pal_b = (decoy_pal_a + 3) % len(CLOTH_PALETTE)
            for pid in p_batch:
                choices = py_rng.choices(train_imgs_by_id[pid], k=args.k_imgs)
                cls_id = pid_to_cls[pid]
                for k_i, cname in enumerate(choices):
                    raw = image_cache[cname]
                    if k_i % 2 == 1:
                        pal = decoy_pal_a if (k_i == 1) else decoy_pal_b
                        raw = recolor_clothes_palette(raw, pal, rng, "random")
                        c_lbl = pal + 1
                    else:
                        c_lbl = 0
                    aug = augment_ci_img(raw, rng)
                    imgs.append(hwc_to_tensor(aug))
                    y_ids.append(cls_id)
                    y_cloths.append(c_lbl)

            x = torch.stack(imgs).to(device)
            yt = torch.tensor(y_ids, dtype=torch.long, device=device)
            ct = torch.tensor(y_cloths, dtype=torch.long, device=device)

            optimizer.zero_grad()
            _, e_id, g_id, p_id, conf = ci_model.encode_features(x)
            w_norm = F.normalize(ci_model.id_classifier.weight, p=2, dim=1)
            l_id = F.cross_entropy(16.0 * F.linear(e_id, w_norm), yt, label_smoothing=0.1)
            l_tri = batch_hard_triplet(e_id, yt, margin=0.32)
            l_adv = F.cross_entropy(ci_model.forward_cloth_adversary(e_id, grl_alpha=grl_alpha), ct)

            b = len(yt)
            same = yt.unsqueeze(0) == yt.unsqueeze(1)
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
            pa, pb = torch.cat([pos_i, neg_i[sel]]), torch.cat([pos_j, neg_j[sel]])
            py_lbl = torch.cat([torch.ones(len(pos_i), dtype=torch.long, device=device), torch.zeros(len(sel), dtype=torch.long, device=device)])
            p_logits = ci_model.compare_embeddings(e_id[pa], e_id[pb], g_id[pa], g_id[pb], p_id[pa], p_id[pb], conf[pa], conf[pb])
            l_pair = F.cross_entropy(p_logits, py_lbl, weight=pair_w)

            loss = 0.25 * l_id + l_tri + args.adv_weight * l_adv + 2.0 * l_pair
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())

        scheduler.step()

        # Dual Validation: Clean + Cross-Color (requiring BOTH clean FPR control AND cross-color F1 improvement!)
        fv_o = encode_dict(ci_model, True, val_orig, device)
        fv_c = encode_dict(ci_model, True, val_cloth, device)
        po, co = score_pair_lists(ci_model, True, val_im1, val_im2, fv_o, fv_o, device)
        pc, cc = score_pair_lists(ci_model, True, val_im1, val_im2, fv_o, fv_c, device)
        mo = compute_classification_metrics(((po >= 0.72) & (co >= 0.32)).astype(np.int64), val_y)
        mc = compute_classification_metrics(((pc >= 0.72) & (cc >= 0.32)).astype(np.int64), val_y)

        # Penalize if clean FPR rises above 1%
        combined = 0.45 * mo["f1"] + 0.55 * mc["f1"] - max(0.0, mo["fpr"] - 0.01) * 5.0
        row = {
            "epoch": ep,
            "loss": round(tot_loss / max(1, len(batches)), 4),
            "val_clean_f1": mo["f1"],
            "val_clean_fpr": mo["fpr"],
            "val_cc_f1": mc["f1"],
            "val_cc_rec": mc["recall"],
            "val_cc_fpr": mc["fpr"],
            "score": round(combined, 4),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(row)
        print(f"Ep {ep}/{args.epochs} ({row['sec']}s) | cleanF1={row['val_clean_f1']:.4f} FPR={row['val_clean_fpr']:.4f} | ccF1={row['val_cc_f1']:.4f} ccRec={row['val_cc_rec']:.4f} ccFPR={row['val_cc_fpr']:.4f}", flush=True)
        if combined > best_score:
            best_score = combined
            torch.save({"model_state_dict": ci_model.state_dict(), "epoch": ep, "history": history}, best_ckpt)

    # Load best experimental checkpoint and evaluate identically vs production baseline on UNSEEN TEST
    best_sd = torch.load(best_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    ci_model.load_state_dict(best_sd)

    test_needed = sorted(set(test_df["image1"]) | set(test_df["image2"]) | {q[0] for q in queries} | {g[0] for g in gallery})
    test_orig = {n: image_cache[n] for n in test_needed}
    t_rng = np.random.default_rng(123)  # Match exact Phase 1 diagnostic seed!
    test_cloth = {n: recolor_clothes_palette(image_cache[n], int(t_rng.integers(0, len(CLOTH_PALETTE))), t_rng, "both") for n in test_needed}
    test_low = {n: np.clip(img.astype(np.float32) * 0.45 - 20.0, 0, 255).astype(np.uint8) for n, img in test_orig.items()}
    def _occ(im):
        o = im.copy(); o[48:96, 8:52] = np.array([110, 115, 120], dtype=np.uint8); return o
    test_occ = {n: _occ(img) for n, img in test_orig.items()}

    base_model = MobileNetV3ReIDNet(pretrained=False, num_classes=0).to(device)
    bsd = torch.load(base_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    base_model.load_state_dict({k: v for k, v in bsd.items() if not k.startswith("id_classifier.")}, strict=True)

    base_eval = evaluate_full_6cat(base_model, False, test_df, queries, gallery, test_orig, test_cloth, test_low, test_occ, device)
    ci_eval = evaluate_full_6cat(ci_model, True, test_df, queries, gallery, test_orig, test_cloth, test_low, test_occ, device)

    onnx_info = export_experimental_onnx(best_ckpt, out_dir / "onnx", allow_untrained_smoke=False)

    final_report = {
        "history": history,
        "production_baseline": base_eval,
        "experimental_ci_reid": ci_eval,
        "experimental_onnx": onnx_info,
    }
    (out_dir / "ci_cuhk03_comparison_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("COMPARISON COMPLETE:", json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
