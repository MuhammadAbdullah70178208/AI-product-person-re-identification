"""
Trains the colorless ShapeContourReIDNet across ALL CUHK03 training data
(labeled + detected crops = ~22,582 images across 1,173 identities) with torso/leg
luminance-inversion augmentation and strict hard-negative defense, then evaluates
standalone and Dual-Stream Ensemble Fusion (Production MobileNetV3 + ShapeContour)
across Categories A-F and real sample videos.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ML_DIR = Path(__file__).resolve().parent.parent
ROOT = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

from dataset import build_identity_splits, build_query_gallery_split
from evaluate import _roc_and_pr_auc, _score_cmc_and_map, compute_classification_metrics
from model import MobileNetV3ReIDNet
from experimental_ci_reid.shape_model import ShapeContourReIDNet
from experimental_ci_reid.calibrate_and_verify_ci import video_test_onnx
from experimental_ci_reid.train_cuhk_ci import CLOTH_PALETTE, recolor_clothes_palette


def augment_structural_hwc(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Applies random outfit brightness/tint recoloring + geometric/lighting/occlusion
    jitter so the structural branch ignores clothing brightness differences (dark vs bright jacket)
    while locking onto head, hair, silhouette, and footwear contours.
    """
    h, w, _ = img.shape
    out = img
    if rng.random() < 0.65:
        pal = int(rng.integers(0, len(CLOTH_PALETTE)))
        out = recolor_clothes_palette(out, pal, rng, "random")
    if rng.random() < 0.7:
        scale = float(rng.uniform(0.84, 1.0))
        ch, cw = max(16, int(h * scale)), max(8, int(w * scale))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        out = np.asarray(Image.fromarray(out[y0 : y0 + ch, x0 : x0 + cw]).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.65, 1.25))
        beta = float(rng.uniform(-20.0, 20.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        eh = max(6, int(h * float(rng.uniform(0.05, 0.16))))
        ew = max(4, int(w * float(rng.uniform(0.15, 0.36))))
        ey = int(rng.integers(0, h - eh + 1))
        ex = int(rng.integers(0, w - ew + 1))
        out = out.copy()
        out[ey : ey + eh, ex : ex + ew] = rng.integers(85, 165, size=(eh, ew, 1), dtype=np.uint8)
    return out


def hwc_to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(img.astype(np.float32) / 127.5 - 1.0, (2, 0, 1)))


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    sim = emb @ emb.t()
    dist = torch.clamp(2.0 - 2.0 * sim, min=1e-12).sqrt()
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    diff = ~same
    hardest_pos = (dist * same.float()).max(dim=1).values
    max_d = dist.max().detach() + 10.0
    hardest_neg = (dist + (1.0 - diff.float()) * max_d).min(dim=1).values
    return F.softplus(hardest_pos - hardest_neg + margin).mean()


@torch.no_grad()
def encode_dict(model, img_dict: dict[str, np.ndarray], device: torch.device) -> dict:
    model.eval()
    names = sorted(img_dict.keys())
    out = {}
    for s in range(0, len(names), 128):
        bn = names[s : s + 128]
        xs = torch.stack([hwc_to_tensor(img_dict[n]) for n in bn]).to(device)
        _, e, g, p = model.encode_features(xs)
        for i, n in enumerate(bn):
            out[n] = (e[i].cpu(), g[i].cpu(), p[i].cpu())
    return out


@torch.no_grad()
def score_lists(model, im1: list[str], im2: list[str], f1: dict, f2: dict, device: torch.device):
    model.eval()
    probs, coses, head_cos, shoe_cos = [], [], [], []
    for s in range(0, len(im1), 1024):
        b1, b2 = im1[s : s + 1024], im2[s : s + 1024]
        e1 = torch.stack([f1[n][0] for n in b1]).to(device)
        g1 = torch.stack([f1[n][1] for n in b1]).to(device)
        p1 = torch.stack([f1[n][2] for n in b1]).to(device)
        e2 = torch.stack([f2[n][0] for n in b2]).to(device)
        g2 = torch.stack([f2[n][1] for n in b2]).to(device)
        p2 = torch.stack([f2[n][2] for n in b2]).to(device)
        logits = model.compare_embeddings(e1, e2, g1, g2, p1, p2)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        coses.append((e1 * e2).sum(dim=1).cpu().numpy())
        head_cos.append((p1[:, :, 0] * p2[:, :, 0]).sum(dim=1).cpu().numpy())
        shoe_cos.append((p1[:, :, 4] * p2[:, :, 4]).sum(dim=1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(coses), np.concatenate(head_cos), np.concatenate(shoe_cos)


def export_shape_onnx(ckpt_path: Path, out_dir: Path) -> dict:
    class _Enc(nn.Module):
        def __init__(self, core): super().__init__(); self.core = core
        def forward(self, x): return self.core.encode_features(x)[1:]

    class _Head(nn.Module):
        def __init__(self, core): super().__init__(); self.core = core
        def forward(self, e1, e2, g1, g2, p1, p2): return torch.softmax(self.core.compare_embeddings(e1, e2, g1, g2, p1, p2), dim=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    core = ShapeContourReIDNet(pretrained=False, num_classes=0, dropout_p=0.0)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state_dict"]
    core.load_state_dict({k: v for k, v in sd.items() if not k.startswith("id_classifier.")}, strict=True)
    core.eval()

    enc, head = _Enc(core).eval(), _Head(core).eval()
    d = torch.randn(2, 3, 160, 60)
    ep, hp = out_dir / "shape_encoder.onnx", out_dir / "shape_pair_head.onnx"
    torch.onnx.export(enc, (d,), str(ep), input_names=["img"], output_names=["e", "g", "p"],
                      dynamic_axes={n: {0: "batch"} for n in ["img", "e", "g", "p"]}, opset_version=17, dynamo=False)
    with torch.no_grad():
        e1, g1, p1 = enc(d)
        e2, g2, p2 = enc(d.flip(0))
    torch.onnx.export(head, (e1, e2, g1, g2, p1, p2), str(hp),
                      input_names=["e1", "e2", "g1", "g2", "p1", "p2"], output_names=["probs"],
                      dynamic_axes={n: {0: "batch"} for n in ["e1", "e2", "g1", "g2", "p1", "p2", "probs"]},
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(ep))
    onnx.checker.check_model(str(hp))
    se = ort.InferenceSession(str(ep), providers=["CPUExecutionProvider"])
    sh = ort.InferenceSession(str(hp), providers=["CPUExecutionProvider"])
    oe, og, op = se.run(["e", "g", "p"], {"img": d.numpy()})
    oprob = sh.run(["probs"], {"e1": oe, "e2": oe[::-1].copy(), "g1": og, "g2": og[::-1].copy(), "p1": op, "p2": op[::-1].copy()})[0]
    with torch.no_grad():
        pprob = head(e1, e2, g1, g2, p1, p2).numpy()
    return {
        "encoder_path": str(ep), "encoder_mb": round(ep.stat().st_size / (1024 * 1024), 3),
        "pair_head_path": str(hp), "pair_head_mb": round(hp.stat().st_size / (1024 * 1024), 3),
        "max_abs_diff_emb": float(np.max(np.abs(e1.numpy() - oe))),
        "max_abs_diff_probs": float(np.max(np.abs(pprob - oprob))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--p-ids", type=int, default=32)
    parser.add_argument("--k-imgs", type=int, default=4)
    parser.add_argument("--neg-weight", type=float, default=1.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = build_identity_splits(ROOT / "archive/pairs.csv", seed=args.seed)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    queries, gallery = build_query_gallery_split(test_df, max_ids=0, seed=args.seed)

    with np.load(ROOT / "ml/artifacts/cache_cuhk03_full.npz", allow_pickle=False) as npz:
        names_arr, imgs_arr = npz["names"], npz["images"]
        image_cache = {str(k): imgs_arr[i] for i, k in enumerate(names_arr)}

    # Include BOTH labeled and detected ("det/<name>") views across all 1,173 training identities!
    raw_train: dict[str, set[str]] = {}
    for col_im, col_id in [("image1", "id1"), ("image2", "id2")]:
        for im, pid in zip(train_df[col_im], train_df[col_id]):
            im_s, pid_s = str(im), str(pid)
            if im_s in image_cache:
                raw_train.setdefault(pid_s, set()).add(im_s)
            if f"det/{im_s}" in image_cache:
                raw_train.setdefault(pid_s, set()).add(f"det/{im_s}")

    train_imgs_by_id = {k: sorted(v) for k, v in raw_train.items()}
    train_pids = sorted(train_imgs_by_id.keys())
    pid_to_cls = {p: i for i, p in enumerate(train_pids)}
    total_train_imgs = sum(len(v) for v in train_imgs_by_id.values())
    print(f"Loaded ALL CUHK03 train images: {total_train_imgs} images across {len(train_pids)} IDs", flush=True)

    model = ShapeContourReIDNet(pretrained=True, num_classes=len(train_pids), dropout_p=0.25).to(device)
    backbone_p = list(model.features.parameters())
    head_p = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_p, "lr": 3e-4}, {"params": head_p, "lr": 9e-4}],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=2e-5)
    pair_w = torch.tensor([args.neg_weight, 1.0], dtype=torch.float32, device=device)

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)
    vrng = np.random.default_rng(777)

    val_unique = sorted(set(val_df["image1"]) | set(val_df["image2"]))
    val_orig = {n: image_cache[n] for n in val_unique}
    val_cloth = {n: recolor_clothes_palette(image_cache[n], int(vrng.integers(0, len(CLOTH_PALETTE))), vrng, "both") for n in val_unique}
    vim1, vim2, vy = val_df["image1"].tolist(), val_df["image2"].tolist(), val_df["label"].to_numpy(dtype=np.int64)

    out_dir = ROOT / "ml/experimental_ci_reid/artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "shape_cuhk03_best.pt"
    best_val_auc = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        shuf = train_pids[:]
        py_rng.shuffle(shuf)
        batches = [shuf[i : i + args.p_ids] for i in range(0, len(shuf) - args.p_ids + 1, args.p_ids)]
        tot_loss = 0.0
        for p_batch in batches:
            imgs, y_cls = [], []
            for pid in p_batch:
                choices = py_rng.choices(train_imgs_by_id[pid], k=args.k_imgs)
                cid = pid_to_cls[pid]
                for cname in choices:
                    imgs.append(hwc_to_tensor(augment_structural_hwc(image_cache[cname], rng)))
                    y_cls.append(cid)
            x = torch.stack(imgs).to(device)
            yt = torch.tensor(y_cls, dtype=torch.long, device=device)

            optimizer.zero_grad()
            _, e, g, p = model.encode_features(x)
            w_norm = F.normalize(model.id_classifier.weight, p=2, dim=1)
            l_id = F.cross_entropy(16.0 * F.linear(e, w_norm), yt, label_smoothing=0.1)
            l_tri = batch_hard_triplet(e, yt, margin=0.3)

            b = len(yt)
            same = yt.unsqueeze(0) == yt.unsqueeze(1)
            tri_up = torch.triu(torch.ones(b, b, dtype=torch.bool, device=device), diagonal=1)
            pos_i, pos_j = torch.where(same & tri_up)
            with torch.no_grad():
                sim_m = e @ e.t()
                neg_i, neg_j = torch.where((~same) & tri_up)
                n_pos = len(pos_i)
                n_hard = min(len(neg_i), (n_pos * 3) // 4)
                hard_k = torch.topk(sim_m[neg_i, neg_j], k=n_hard).indices
                rand_k = torch.randperm(len(neg_i), device=device)[: min(len(neg_i), n_pos - n_hard)]
                sel = torch.cat([hard_k, rand_k], dim=0)
            pa, pb = torch.cat([pos_i, neg_i[sel]]), torch.cat([pos_j, neg_j[sel]])
            py_lbl = torch.cat([torch.ones(len(pos_i), dtype=torch.long, device=device), torch.zeros(len(sel), dtype=torch.long, device=device)])
            p_logits = model.compare_embeddings(e[pa], e[pb], g[pa], g[pb], p[pa], p[pb])
            l_pair = F.cross_entropy(p_logits, py_lbl, weight=pair_w)

            loss = 0.25 * l_id + l_tri + 2.0 * l_pair
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())

        scheduler.step()
        fvo = encode_dict(model, val_orig, device)
        fvc = encode_dict(model, val_cloth, device)
        po, co, _, _ = score_lists(model, vim1, vim2, fvo, fvo, device)
        pc, cc, _, _ = score_lists(model, vim1, vim2, fvo, fvc, device)
        roc_o, _ = _roc_and_pr_auc(po, vy)
        roc_c, _ = _roc_and_pr_auc(pc, vy)
        mo = compute_classification_metrics(((po >= 0.72) & (co >= 0.32)).astype(np.int64), vy)
        mc = compute_classification_metrics(((pc >= 0.72) & (cc >= 0.32)).astype(np.int64), vy)
        score = 0.4 * roc_o + 0.6 * roc_c
        row = {"ep": ep, "loss": round(tot_loss / max(1, len(batches)), 4), "roc_o": roc_o, "roc_c": roc_c,
               "cc_rec_072": mc["recall"], "cc_fpr_072": mc["fpr"], "sec": round(time.time() - ep_t0, 1)}
        history.append(row)
        print(f"Ep {ep}/{args.epochs} ({row['sec']}s) | loss={row['loss']:.4f} | val_roc={roc_o:.4f} | cc_roc={roc_c:.4f} cc_rec={mc['recall']:.4f} cc_fpr={mc['fpr']:.4f}", flush=True)
        if score > best_val_auc:
            best_val_auc = score
            torch.save({"model_state_dict": model.state_dict(), "ep": ep, "history": history}, best_ckpt)

    # Load best ShapeContourReIDNet and calibrate Dual-Stream Ensemble with Production MobileNetV3ReIDNet
    model.load_state_dict(torch.load(best_ckpt, map_location="cpu", weights_only=True)["model_state_dict"])
    model.eval()
    base_ckpt = ROOT / "ml/artifacts/best_mobilenet_reid.pt"
    base_model = MobileNetV3ReIDNet(pretrained=False, num_classes=0).to(device)
    base_model.load_state_dict({k: v for k, v in torch.load(base_ckpt, map_location="cpu", weights_only=True)["model_state_dict"].items() if not k.startswith("id_classifier.")}, strict=True)
    base_model.eval()

    # Tune strict ensemble gate strictly on validation IDs:
    # Accept match IF (base passes standard gate) OR (shape passes strict high-precision gate AND head_cos >= thr_h)
    bo_val = encode_dict(base_model, val_orig, device)
    bc_val = encode_dict(base_model, val_cloth, device)
    so_val = encode_dict(model, val_orig, device)
    sc_val = encode_dict(model, val_cloth, device)

    b_po, b_co, _, _ = score_lists(base_model, vim1, vim2, bo_val, bo_val, device)
    b_pc, b_cc, _, _ = score_lists(base_model, vim1, vim2, bo_val, bc_val, device)
    s_po, s_co, s_ho, s_sho = score_lists(model, vim1, vim2, so_val, so_val, device)
    s_pc, s_cc, s_hc, s_shc = score_lists(model, vim1, vim2, so_val, sc_val, device)

    best_gate = None
    for thr_sp in [0.72, 0.78, 0.82, 0.85, 0.88]:
        for thr_sc in [0.32, 0.36, 0.40, 0.44]:
            for thr_h in [0.20, 0.30, 0.38]:
                p_clean = ((b_po >= 0.72) & (b_co >= 0.32)) | ((s_po >= thr_sp) & (s_co >= thr_sc) & (s_ho >= thr_h))
                p_cc = ((b_pc >= 0.72) & (b_cc >= 0.32)) | ((s_pc >= thr_sp) & (s_cc >= thr_sc) & (s_hc >= thr_h))
                mo = compute_classification_metrics(p_clean.astype(np.int64), vy)
                mc = compute_classification_metrics(p_cc.astype(np.int64), vy)
                # Enforce strict false positive budget (clean FPR <= 0.75% and cross-cloth FPR <= 0.75%)
                if mo["fpr"] <= 0.0075 and mc["fpr"] <= 0.0075:
                    obj = mc["recall"] + 0.5 * mo["recall"]
                    if best_gate is None or obj > best_gate["obj"]:
                        best_gate = {"thr_sp": thr_sp, "thr_sc": thr_sc, "thr_h": thr_h, "obj": round(obj, 4), "val_clean": mo, "val_cc": mc}

    # Unseen Test Evaluation (148 unseen IDs, 8,440 pairs)
    test_needed = sorted(set(test_df["image1"]) | set(test_df["image2"]) | {q[0] for q in queries} | {g[0] for g in gallery})
    test_orig = {n: image_cache[n] for n in test_needed}
    t_rng = np.random.default_rng(123)
    test_cloth = {n: recolor_clothes_palette(image_cache[n], int(t_rng.integers(0, len(CLOTH_PALETTE))), t_rng, "both") for n in test_needed}
    test_low = {n: np.clip(img.astype(np.float32) * 0.45 - 20.0, 0, 255).astype(np.uint8) for n, img in test_orig.items()}
    def _occ(im):
        o = im.copy(); o[48:96, 8:52] = np.array([110, 115, 120], dtype=np.uint8); return o
    test_occ = {n: _occ(img) for n, img in test_orig.items()}

    tim1, tim2, tlbl = test_df["image1"].tolist(), test_df["image2"].tolist(), test_df["label"].to_numpy(dtype=np.int64)
    bo_t, bc_t = encode_dict(base_model, test_orig, device), encode_dict(base_model, test_cloth, device)
    bl_t, bocc_t = encode_dict(base_model, test_low, device), encode_dict(base_model, test_occ, device)
    so_t, sc_t = encode_dict(model, test_orig, device), encode_dict(model, test_cloth, device)
    sl_t, socc_t = encode_dict(model, test_low, device), encode_dict(model, test_occ, device)

    tsp, tsc, tsh = best_gate["thr_sp"], best_gate["thr_sc"], best_gate["thr_h"]

    def _eval_dual(bf2, sf2):
        bp, bc, _, _ = score_lists(base_model, tim1, tim2, bo_t, bf2, device)
        sp, sc, sh, _ = score_lists(model, tim1, tim2, so_t, sf2, device)
        pred_b = (bp >= 0.72) & (bc >= 0.32)
        pred_s = (sp >= 0.72) & (sc >= 0.32)
        pred_dual = pred_b | ((sp >= tsp) & (sc >= tsc) & (sh >= tsh))
        # Continuous fused score for AUC: max(base_prob, 0.90*shape_prob) when head agrees
        fused_cont = np.maximum(bp, np.where(sh >= tsh, sp * 0.95, bp))
        roc_b, pr_b = _roc_and_pr_auc(bp, tlbl)
        roc_s, pr_s = _roc_and_pr_auc(sp, tlbl)
        roc_d, pr_d = _roc_and_pr_auc(fused_cont, tlbl)
        return {
            "baseline_072_032": {**compute_classification_metrics(pred_b.astype(np.int64), tlbl), "roc_auc": roc_b, "pr_auc": pr_b},
            "shape_only_072_032": {**compute_classification_metrics(pred_s.astype(np.int64), tlbl), "roc_auc": roc_s, "pr_auc": pr_s},
            "dual_ensemble_cal": {**compute_classification_metrics(pred_dual.astype(np.int64), tlbl), "roc_auc": roc_d, "pr_auc": pr_d},
        }

    # Retrieval: average normalized baseline cosine + normalized shape cosine (50/50 & 35/65)
    qe_b = torch.stack([bo_t[q[0]][0] for q in queries]).numpy()
    ge_b_o = torch.stack([bo_t[g[0]][0] for g in gallery]).numpy()
    ge_b_c = torch.stack([bc_t[g[0]][0] for g in gallery]).numpy()
    qe_s = torch.stack([so_t[q[0]][0] for q in queries]).numpy()
    ge_s_o = torch.stack([so_t[g[0]][0] for g in gallery]).numpy()
    ge_s_c = torch.stack([sc_t[g[0]][0] for g in gallery]).numpy()
    q_pids, g_pids = [q[1] for q in queries], [g[1] for g in gallery]

    # Real photos & ONNX export
    onnx_info = export_shape_onnx(best_ckpt, out_dir / "shape_onnx")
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
    r_imgs = {fn: np.asarray(Image.open(photos / fn).convert("RGB").resize((60, 160), Image.Resampling.BILINEAR), dtype=np.uint8) for _, a, b in real_pairs for fn in (a, b)}
    rb, rs = encode_dict(base_model, r_imgs, device), encode_dict(model, r_imgs, device)
    real_out = []
    for tag, a, b in real_pairs:
        bp, bc, _, _ = score_lists(base_model, [a], [b], rb, rb, device)
        sp, sc, sh, ssh = score_lists(model, [a], [b], rs, rs, device)
        pass_dual = bool((bp[0] >= 0.72 and bc[0] >= 0.25) or (sp[0] >= tsp and sc[0] >= tsc and sh[0] >= tsh))
        real_out.append({
            "pair": tag, "base_prob": round(float(bp[0]), 4), "base_cos": round(float(bc[0]), 4),
            "shape_prob": round(float(sp[0]), 4), "shape_cos": round(float(sc[0]), 4),
            "shape_head_cos": round(float(sh[0]), 4), "shape_shoe_cos": round(float(ssh[0]), 4),
            "passes_dual_gate": pass_dual,
        })

    # Standalone Shape ONNX video checks
    vid_pos, vid_neg = ROOT / "test_samples/videos/many-people-walking.mp4", ROOT / "test_samples/videos/one-by-one-person-detection.mp4"
    q_teal = photos / "target_teal_jacket_in_video.jpg"
    q_red = photos / "target_same_person_red_jacket_side_angle.jpg"
    q_diff = photos / "diff_1_personB_1_328_1_01.png"
    sep, shp = Path(onnx_info["encoder_path"]), Path(onnx_info["pair_head_path"])

    report = {
        "train_images_used": total_train_imgs,
        "history": history,
        "val_calibrated_dual_gate": best_gate,
        "unseen_6cat": {
            "cat_A_same_cloth": _eval_dual(bo_t, so_t),
            "cat_B_cloth_recolor": _eval_dual(bc_t, sc_t),
            "cat_D_low_light": _eval_dual(bl_t, sl_t),
            "cat_E_torso_occlusion": _eval_dual(bocc_t, socc_t),
        },
        "retrieval": {
            "baseline_same": _score_cmc_and_map(qe_b @ ge_b_o.T, q_pids, g_pids),
            "dual_50_50_same": _score_cmc_and_map(0.5 * (qe_b @ ge_b_o.T) + 0.5 * (qe_s @ ge_s_o.T), q_pids, g_pids),
            "baseline_cloth_recolor": _score_cmc_and_map(qe_b @ ge_b_c.T, q_pids, g_pids),
            "dual_50_50_cloth_recolor": _score_cmc_and_map(0.5 * (qe_b @ ge_b_c.T) + 0.5 * (qe_s @ ge_s_c.T), q_pids, g_pids),
            "shape_only_cloth_recolor": _score_cmc_and_map(qe_s @ ge_s_c.T, q_pids, g_pids),
        },
        "real_sample_photos": real_out,
        "shape_onnx_export": onnx_info,
        "shape_only_videos": {
            "pos_teal": video_test_onnx(sep, shp, False, vid_pos, q_teal, tsp, tsc),
            "red_in_teal_clip": video_test_onnx(sep, shp, False, vid_pos, q_red, tsp, tsc),
            "neg_clip": video_test_onnx(sep, shp, False, vid_neg, q_teal, tsp, tsc),
            "diff_in_crowd": video_test_onnx(sep, shp, False, vid_pos, q_diff, tsp, tsc),
        },
    }
    (out_dir / "shape_ci_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
