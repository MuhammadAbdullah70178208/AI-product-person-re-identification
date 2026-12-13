"""
Identical-condition 6-category benchmark comparing existing production MobileNetV3ReIDNet
against experimental CI_MobileNetV3Net on identity-disjoint PRCC / LTCC splits.

Does NOT touch any production weights or report experimental numbers as production metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_DIR))

from evaluate import _roc_and_pr_auc, _score_cmc_and_map, compute_classification_metrics
from model import MobileNetV3ReIDNet
from train_accurate_reid import apply_cloth_recolor_hwc
from experimental_ci_reid.datasets import (
    ReIDRecord,
    build_cross_clothing_pairs,
    inspect_dataset_availability,
    load_ltcc_splits,
    load_prcc_splits,
    load_resized_hwc,
)
from experimental_ci_reid.model import CI_MobileNetV3Net


def _to_tensor(hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(hwc.astype(np.float32) / 127.5 - 1.0, (2, 0, 1)))


def _apply_low_light(hwc: np.ndarray) -> np.ndarray:
    return np.clip(hwc.astype(np.float32) * 0.45 - 20.0, 0, 255).astype(np.uint8)


def _apply_occlusion(hwc: np.ndarray) -> np.ndarray:
    out = hwc.copy()
    out[48:96, 8:52] = np.array([110, 115, 120], dtype=np.uint8)
    return out


@torch.no_grad()
def _score_pairs(model, is_ci: bool, pairs: list[tuple[ReIDRecord, ReIDRecord, int]], img_map_a: dict, img_map_b: dict, device: torch.device):
    model.eval()
    probs, coses = [], []
    for s in range(0, len(pairs), 128):
        chunk = pairs[s : s + 128]
        x1 = torch.stack([_to_tensor(img_map_a[str(a.path)]) for a, _, _ in chunk]).to(device)
        x2 = torch.stack([_to_tensor(img_map_b[str(b.path)]) for _, b, _ in chunk]).to(device)
        if is_ci:
            _, e1, g1, p1, c1 = model.encode_features(x1)
            _, e2, g2, p2, c2 = model.encode_features(x2)
            logits = model.compare_embeddings(e1, e2, g1, g2, p1, p2, c1, c2)
        else:
            _, e1, g1, p1 = model.encode_features(x1)
            _, e2, g2, p2 = model.encode_features(x2)
            logits = model.compare_embeddings(e1, e2, g1, g2, p1, p2)
        pr = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        cs = (e1 * e2).sum(dim=1).cpu().numpy()
        probs.append(pr)
        coses.append(cs)
    return np.concatenate(probs), np.concatenate(coses)


@torch.no_grad()
def _score_retrieval(model, queries: list[ReIDRecord], gallery: list[ReIDRecord], img_map: dict, device: torch.device) -> dict:
    model.eval()
    def _enc(recs):
        es = []
        for s in range(0, len(recs), 128):
            xs = torch.stack([_to_tensor(img_map[str(r.path)]) for r in recs[s : s + 128]]).to(device)
            outs = model.encode_features(xs)
            es.append(outs[1].cpu())
        return torch.cat(es, dim=0)

    qe = _enc(queries)
    ge = _enc(gallery)
    sim = (qe @ ge.t()).numpy()
    return _score_cmc_and_map(sim, [q.pid for q in queries], [g.pid for g in gallery])


def evaluate_model_suite(model, is_ci: bool, dataset: str, splits: dict, device: torch.device, thr_p: float = 0.72, thr_cos: float = 0.32) -> dict:
    if dataset == "prcc":
        test_recs = splits["test_A"] + splits["test_B"] + splits["test_C"]
        q_same, g_same = splits["test_A"], splits["test_B"]
        q_cc, g_cc = splits["test_C"], splits["test_A"]
    else:
        test_recs = splits["query"] + splits["gallery"]
        q_all, g_all = splits["query"], splits["gallery"]
        q_same = [q for q in q_all if any(g.pid == q.pid and g.cloth_id == q.cloth_id for g in g_all)]
        g_same = g_all
        q_cc = [q for q in q_all if any(g.pid == q.pid and g.cloth_id != q.cloth_id for g in g_all)]
        g_cc = g_all

    img_orig = {str(r.path): load_resized_hwc(r.path) for r in test_recs}
    img_dark = {k: _apply_low_light(v) for k, v in img_orig.items()}
    img_occ = {k: _apply_occlusion(v) for k, v in img_orig.items()}

    pair_sets = build_cross_clothing_pairs(test_recs, seed=42)
    neg = pair_sets["cat_F_diff_id_negatives"]

    def _eval_subset(pos_pairs, img_b):
        mixed = pos_pairs + neg
        y = np.array([lbl for _, _, lbl in mixed], dtype=np.int64)
        pr, cs = _score_pairs(model, is_ci, mixed, img_orig, img_b, device)
        roc, pr_auc = _roc_and_pr_auc(pr, y)
        m = compute_classification_metrics(((pr >= thr_p) & (cs >= thr_cos)).astype(np.int64), y)
        m["roc_auc"] = roc
        m["pr_auc"] = pr_auc
        return m

    return {
        "cat_A_same_cloth": _eval_subset(pair_sets["cat_A_same_cloth"], img_orig),
        "cat_B_diff_cloth": _eval_subset(pair_sets["cat_B_diff_cloth"], img_orig),
        "cat_D_low_light": _eval_subset(pair_sets["cat_A_same_cloth"], img_dark),
        "cat_E_partial_occlusion": _eval_subset(pair_sets["cat_A_same_cloth"], img_occ),
        "retrieval_same_cloth": _score_retrieval(model, q_same, g_same, img_orig, device) if q_same else {},
        "retrieval_cross_clothing": _score_retrieval(model, q_cc, g_cc, img_orig, device) if q_cc else {},
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline vs experimental CI-ReID on PRCC or LTCC")
    parser.add_argument("--dataset", choices=["prcc", "ltcc"], default="prcc")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--baseline-ckpt", type=Path, default=Path(r"d:\RESEARCH\ml\artifacts\best_mobilenet_reid.pt"))
    parser.add_argument("--ci-ckpt", type=Path, default=None)
    args = parser.parse_args()

    status = inspect_dataset_availability(
        prcc_dir=args.data_root if args.dataset == "prcc" else None,
        ltcc_dir=args.data_root if args.dataset == "ltcc" else None,
    )
    if not status[args.dataset]["ready"]:
        print(json.dumps({"stopped": "RULE_8_DATASET_UNAVAILABLE", "dataset": args.dataset, **status[args.dataset]}, indent=2))
        sys.exit(0)

    splits = load_prcc_splits(args.data_root or Path(r"d:\RESEARCH\datasets\prcc")) if args.dataset == "prcc" else load_ltcc_splits(args.data_root or Path(r"d:\RESEARCH\datasets\ltcc"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_sd = torch.load(args.baseline_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    base_model = MobileNetV3ReIDNet(pretrained=False, num_classes=0).to(device)
    base_model.load_state_dict({k: v for k, v in base_sd.items() if not k.startswith("id_classifier.")}, strict=True)

    results = {"production_baseline": evaluate_model_suite(base_model, False, args.dataset, splits, device)}
    if args.ci_ckpt and args.ci_ckpt.exists():
        ci_sd = torch.load(args.ci_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
        ci_model = CI_MobileNetV3Net(pretrained=False, num_ids=0, num_clothes=0).to(device)
        ci_model.load_state_dict({k: v for k, v in ci_sd.items() if not k.startswith(("id_classifier.", "cloth_classifier."))}, strict=True)
        results["experimental_ci"] = evaluate_model_suite(ci_model, True, args.dataset, splits, device)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
