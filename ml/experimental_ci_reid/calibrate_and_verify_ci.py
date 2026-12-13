"""
Calibrates experimental CI_MobileNetV3Net PairHead + threshold strictly on unseen
CUHK03 validation identities, re-exports experimental ONNX, and benchmarks
all 6 diagnostic categories + real sample videos vs production baseline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent.parent
ROOT = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

from dataset import build_identity_splits, build_query_gallery_split
from evaluate import _roc_and_pr_auc, _score_cmc_and_map, compute_classification_metrics
from model import MobileNetV3ReIDNet
from experimental_ci_reid.model import CI_MobileNetV3Net
from experimental_ci_reid.export_ci_onnx import export_experimental_onnx
from experimental_ci_reid.train_cuhk_ci import (
    CLOTH_PALETTE,
    encode_dict,
    evaluate_full_6cat,
    recolor_clothes_palette,
    score_pair_lists,
)
from video_search import detect_pedestrians_in_frame, format_timestamp


def calibrate_pair_head(ci_model: CI_MobileNetV3Net, train_df, val_df, image_cache, device: torch.device, neg_weight: float = 1.65):
    """Fine-tune PairHead only on cached original + cloth-recolored training pairs, selecting thr on val."""
    tr_unique = sorted(set(train_df["image1"]) | set(train_df["image2"]))
    rng = np.random.default_rng(101)
    tr_orig = {n: image_cache[n] for n in tr_unique if n in image_cache}
    tr_cloth = {n: recolor_clothes_palette(image_cache[n], int(rng.integers(0, len(CLOTH_PALETTE))), rng, "both") for n in tr_orig}

    fo = encode_dict(ci_model, True, tr_orig, device)
    fc = encode_dict(ci_model, True, tr_cloth, device)

    valid_mask = [a in fo and b in fo for a, b in zip(train_df["image1"], train_df["image2"])]
    im1 = [a for a, ok in zip(train_df["image1"], valid_mask) if ok]
    im2 = [b for b, ok in zip(train_df["image2"], valid_mask) if ok]
    y_all = torch.from_numpy(train_df["label"].to_numpy(dtype=np.int64)[valid_mask].copy())

    e1 = torch.stack([fo[n][0] for n in im1])
    g1 = torch.stack([fo[n][1] for n in im1])
    p1 = torch.stack([fo[n][2] for n in im1])
    c1 = torch.stack([fo[n][3] for n in im1])

    use_cc = rng.random(len(im2)) < 0.50
    e2 = torch.stack([fc[n][0] if use_cc[i] else fo[n][0] for i, n in enumerate(im2)])
    g2 = torch.stack([fc[n][1] if use_cc[i] else fo[n][1] for i, n in enumerate(im2)])
    p2 = torch.stack([fc[n][2] if use_cc[i] else fo[n][2] for i, n in enumerate(im2)])
    c2 = torch.stack([fc[n][3] if use_cc[i] else fo[n][3] for i, n in enumerate(im2)])

    # Validation splits (identity-disjoint)
    val_unique = sorted(set(val_df["image1"]) | set(val_df["image2"]))
    vrng = np.random.default_rng(777)
    vo = encode_dict(ci_model, True, {n: image_cache[n] for n in val_unique}, device)
    vc = encode_dict(ci_model, True, {n: recolor_clothes_palette(image_cache[n], int(vrng.integers(0, len(CLOTH_PALETTE))), vrng, "both") for n in val_unique}, device)
    vim1, vim2 = val_df["image1"].tolist(), val_df["image2"].tolist()
    vy = val_df["label"].to_numpy(dtype=np.int64)

    for p in ci_model.parameters():
        p.requires_grad = False
    for p in ci_model.pair_head.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(ci_model.pair_head.parameters(), lr=4e-4, weight_decay=1e-4)
    pw = torch.tensor([neg_weight, 1.0], dtype=torch.float32, device=device)

    best_state = {k: v.clone() for k, v in ci_model.state_dict().items()}
    best_obj = -1.0
    for ep in range(1, 7):
        ci_model.pair_head.train()
        perm = torch.randperm(len(y_all))
        for s in range(0, len(y_all), 1024):
            idx = perm[s : s + 1024]
            opt.zero_grad()
            logits = ci_model.compare_embeddings(
                e1[idx].to(device), e2[idx].to(device),
                g1[idx].to(device), g2[idx].to(device),
                p1[idx].to(device), p2[idx].to(device),
                c1[idx].to(device), c2[idx].to(device),
            )
            tgt = y_all[idx].to(device)
            ce = F.cross_entropy(logits, tgt, weight=pw, reduction="none")
            pt = torch.softmax(logits, dim=1).gather(1, tgt.unsqueeze(1)).squeeze(1).detach()
            ((ce * ((1.0 - pt).pow(1.5) + 0.15)).mean()).backward()
            opt.step()

        ci_model.eval()
        po, co = score_pair_lists(ci_model, True, vim1, vim2, vo, vo, device)
        pc, cc = score_pair_lists(ci_model, True, vim1, vim2, vo, vc, device)
        mo = compute_classification_metrics(((po >= 0.55) & (co >= 0.25)).astype(np.int64), vy)
        mc = compute_classification_metrics(((pc >= 0.55) & (cc >= 0.25)).astype(np.int64), vy)
        obj = 0.45 * mo["f1"] + 0.55 * mc["f1"] - max(0.0, mo["fpr"] - 0.01) * 6.0
        print(f"Calib {ep}/6 | val_clean F1={mo['f1']:.4f} FPR={mo['fpr']:.4f} | val_cc F1={mc['f1']:.4f} Rec={mc['recall']:.4f} FPR={mc['fpr']:.4f}")
        if obj > best_obj:
            best_obj = obj
            best_state = {k: v.clone() for k, v in ci_model.state_dict().items()}

    ci_model.load_state_dict(best_state)
    # Sweep threshold on validation set strictly to guarantee clean FPR <= 0.8% and cc FPR <= 0.8%
    po, co = score_pair_lists(ci_model, True, vim1, vim2, vo, vo, device)
    pc, cc = score_pair_lists(ci_model, True, vim1, vim2, vo, vc, device)
    best_op = None
    for thr_p in [0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.72]:
        for thr_c in [0.18, 0.20, 0.22, 0.25, 0.28, 0.32]:
            mo = compute_classification_metrics(((po >= thr_p) & (co >= thr_c)).astype(np.int64), vy)
            mc = compute_classification_metrics(((pc >= thr_p) & (cc >= thr_c)).astype(np.int64), vy)
            if mo["fpr"] <= 0.008 and mc["fpr"] <= 0.008:
                score = mc["recall"] + 0.3 * mo["recall"]
                if best_op is None or score > best_op["score"]:
                    best_op = {"thr_p": thr_p, "thr_c": thr_c, "score": round(score, 4), "val_clean": mo, "val_cc": mc}
    return best_op


def video_test_onnx(enc_path: Path, head_path: Path, is_ci: bool, vid_path: Path, query_path: Path, thr_p: float, thr_cos: float) -> dict:
    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(str(head_path), providers=["CPUExecutionProvider"])

    def _prep(bgr):
        rgb = cv2.cvtColor(cv2.resize(bgr, (60, 160)), cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        return np.transpose(rgb, (2, 0, 1)).astype(np.float32)

    qbgr = cv2.imread(str(query_path))
    qinp = _prep(qbgr)[None, ...]
    qouts = enc.run(None, {"img": qinp})

    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps)))
    fgbg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=False)
    frame_idx = 0
    hits = []
    peak = {"time": "00:00.0", "prob": 0.0, "cos": 0.0}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            boxes = detect_pedestrians_in_frame(frame, fgbg=fgbg)
            crops = []
            for (bx, by, bw, bh), _ in boxes:
                if bw < 24 or bh < 60 or bh < bw * 1.1:
                    continue
                cr = frame[by : by + bh, bx : bx + bw]
                if cr.size > 0 and float(np.std(cv2.cvtColor(cr, cv2.COLOR_BGR2GRAY))) >= 18.0:
                    crops.append(_prep(cr))
            if crops:
                batch = np.stack(crops, axis=0)
                couts = enc.run(None, {"img": batch})
                n = len(crops)
                feed = {
                    "e1": np.repeat(qouts[0], n, axis=0), "e2": couts[0],
                    "g1": np.repeat(qouts[1], n, axis=0), "g2": couts[1],
                    "p1": np.repeat(qouts[2], n, axis=0), "p2": couts[2],
                }
                if is_ci:
                    feed["c1"] = np.repeat(qouts[3], n, axis=0)
                    feed["c2"] = couts[3]
                probs = head.run(["probs"], feed)[0][:, 1]
                coses = np.sum(feed["e1"] * feed["e2"], axis=1)
                best_g = -1.0
                best_p, best_c = 0.0, 0.0
                for pi, ci in zip(probs, coses):
                    gp = float(pi) if float(ci) >= thr_cos else min(float(pi), 0.49)
                    if gp > best_g:
                        best_g, best_p, best_c = gp, float(pi), float(ci)
                if best_g > peak["prob"]:
                    peak = {"time": format_timestamp(frame_idx / fps), "prob": round(best_p, 4), "cos": round(best_c, 4)}
                if best_g >= thr_p and best_c >= thr_cos:
                    hits.append({"time": format_timestamp(frame_idx / fps), "prob": round(best_p, 4), "cos": round(best_c, 4)})
        elif frame_idx % 4 == 0:
            h_i, w_i = frame.shape[:2]
            sc = min(1.0, 960.0 / max(w_i, h_i))
            fgbg.apply(cv2.resize(frame, (int(w_i * sc), int(h_i * sc))) if sc < 1.0 else frame)
        frame_idx += 1
    cap.release()
    return {"matches_count": len(hits), "peak": peak, "top_hits": sorted(hits, key=lambda x: -x["prob"])[:5]}


def main():
    device = torch.device("cpu")
    out_dir = ROOT / "ml/experimental_ci_reid/artifacts"
    ci_ckpt = out_dir / "ci_cuhk03_best.pt"
    splits = build_identity_splits(ROOT / "archive/pairs.csv", seed=42)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    queries, gallery = build_query_gallery_split(test_df, max_ids=0, seed=42)

    with np.load(ROOT / "ml/artifacts/cache_cuhk03_full.npz", allow_pickle=False) as npz:
        names_arr, imgs_arr = npz["names"], npz["images"]
        image_cache = {str(k): imgs_arr[i] for i, k in enumerate(names_arr)}

    ci_model = CI_MobileNetV3Net(pretrained=False, num_ids=0, num_clothes=0).to(device)
    sd = torch.load(ci_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    ci_model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("id_classifier.", "cloth_classifier."))}, strict=True)

    best_op = calibrate_pair_head(ci_model, train_df, val_df, image_cache, device, neg_weight=1.65)
    cal_ckpt = out_dir / "ci_cuhk03_calibrated.pt"
    torch.save({"model_state_dict": ci_model.state_dict(), "calibrated_operating_point": best_op}, cal_ckpt)
    onnx_info = export_experimental_onnx(cal_ckpt, out_dir / "onnx", allow_untrained_smoke=False)

    # Evaluate calibrated model on unseen test set at both standard (0.72/0.32) AND val-calibrated point
    test_needed = sorted(set(test_df["image1"]) | set(test_df["image2"]) | {q[0] for q in queries} | {g[0] for g in gallery})
    test_orig = {n: image_cache[n] for n in test_needed}
    t_rng = np.random.default_rng(123)
    test_cloth = {n: recolor_clothes_palette(image_cache[n], int(t_rng.integers(0, len(CLOTH_PALETTE))), t_rng, "both") for n in test_needed}
    test_low = {n: np.clip(img.astype(np.float32) * 0.45 - 20.0, 0, 255).astype(np.uint8) for n, img in test_orig.items()}
    def _occ(im):
        o = im.copy(); o[48:96, 8:52] = np.array([110, 115, 120], dtype=np.uint8); return o
    test_occ = {n: _occ(img) for n, img in test_orig.items()}

    ci_eval = evaluate_full_6cat(ci_model, True, test_df, queries, gallery, test_orig, test_cloth, test_low, test_occ, device)

    # Evaluate val-selected operating point on unseen test set
    tp_sel, tc_sel = best_op["thr_p"], best_op["thr_c"]
    fo = encode_dict(ci_model, True, test_orig, device)
    fc = encode_dict(ci_model, True, test_cloth, device)
    im1, im2 = test_df["image1"].tolist(), test_df["image2"].tolist()
    lbl = test_df["label"].to_numpy(dtype=np.int64)
    pa, ca = score_pair_lists(ci_model, True, im1, im2, fo, fo, device)
    pb, cb = score_pair_lists(ci_model, True, im1, im2, fo, fc, device)
    val_sel_test = {
        "threshold_prob": tp_sel,
        "threshold_cos": tc_sel,
        "unseen_cat_A_same_cloth": compute_classification_metrics(((pa >= tp_sel) & (ca >= tc_sel)).astype(np.int64), lbl),
        "unseen_cat_B_cloth_recolor": compute_classification_metrics(((pb >= tp_sel) & (cb >= tc_sel)).astype(np.int64), lbl),
    }

    # Real video comparison (Baseline ONNX vs Calibrated CI-ReID ONNX)
    vid_pos = ROOT / "test_samples/videos/many-people-walking.mp4"
    vid_neg = ROOT / "test_samples/videos/one-by-one-person-detection.mp4"
    q_teal = ROOT / "test_samples/photos/target_teal_jacket_in_video.jpg"
    q_red = ROOT / "test_samples/photos/target_same_person_red_jacket_side_angle.jpg"
    q_diff = ROOT / "test_samples/photos/diff_1_personB_1_328_1_01.png"

    b_enc, b_head = ROOT / "web/public/models/reid_encoder.onnx", ROOT / "web/public/models/reid_pair_head.onnx"
    c_enc, c_head = Path(onnx_info["encoder_path"]), Path(onnx_info["pair_head_path"])

    video_comp = {
        "baseline_pos_teal_clip": video_test_onnx(b_enc, b_head, False, vid_pos, q_teal, 0.72, 0.32),
        "baseline_cloth_red_in_teal_clip": video_test_onnx(b_enc, b_head, False, vid_pos, q_red, 0.72, 0.32),
        "baseline_neg_clip": video_test_onnx(b_enc, b_head, False, vid_neg, q_teal, 0.72, 0.32),
        "baseline_diff_person_in_crowd": video_test_onnx(b_enc, b_head, False, vid_pos, q_diff, 0.72, 0.32),
        "ci_pos_teal_clip": video_test_onnx(c_enc, c_head, True, vid_pos, q_teal, tp_sel, tc_sel),
        "ci_cloth_red_in_teal_clip": video_test_onnx(c_enc, c_head, True, vid_pos, q_red, tp_sel, tc_sel),
        "ci_neg_clip": video_test_onnx(c_enc, c_head, True, vid_neg, q_teal, tp_sel, tc_sel),
        "ci_diff_person_in_crowd": video_test_onnx(c_enc, c_head, True, vid_pos, q_diff, tp_sel, tc_sel),
    }

    report = {
        "calibrated_operating_point": best_op,
        "val_selected_unseen_test": val_sel_test,
        "ci_eval_standard_gates": ci_eval,
        "onnx_export": onnx_info,
        "real_video_comparison": video_comp,
    }
    (out_dir / "ci_calibrated_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
