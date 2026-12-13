"""
Dataset availability checker and strictly identity-disjoint loaders for
PRCC (Sun Yat-sen Univ) and LTCC (Fudan Univ) cloth-changing Re-ID benchmarks.

All external datasets require user acknowledgment of non-commercial academic
licenses; this module never downloads restricted archives automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Iterable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMG_WIDTH = 60
IMG_HEIGHT = 160

DATASET_GUIDANCE = {
    "prcc": {
        "expected_dir": Path(r"d:\RESEARCH\datasets\prcc"),
        "required_subdirs": ["rgb/train", "rgb/test/A", "rgb/test/B", "rgb/test/C"],
        "license": "Academic & non-commercial research use only (iSEE Lab, Sun Yat-sen University).",
        "access": "Download official archive from iSEE Lab PRCC project page after accepting academic terms.",
    },
    "ltcc": {
        "expected_dir": Path(r"d:\RESEARCH\datasets\ltcc"),
        "required_subdirs": ["train", "query", "test"],
        "license": "Academic & non-commercial research use only (Fudan University).",
        "access": "Obtain via Xuelin Qian / Fudan LTCC project agreement or gated HuggingFace Paipile/ltcc-h5.",
    },
}


@dataclass(frozen=True)
class ReIDRecord:
    path: Path
    pid: str
    cloth_id: int
    cam_id: str
    split: str


def inspect_dataset_availability(
    prcc_dir: Path | None = None,
    ltcc_dir: Path | None = None,
) -> dict[str, dict]:
    """Check whether PRCC and/or LTCC exist locally with valid directory structure."""
    targets = {
        "prcc": prcc_dir or DATASET_GUIDANCE["prcc"]["expected_dir"],
        "ltcc": ltcc_dir or DATASET_GUIDANCE["ltcc"]["expected_dir"],
    }
    report: dict[str, dict] = {}
    for name, root in targets.items():
        reqs = DATASET_GUIDANCE[name]["required_subdirs"]
        missing = [sub for sub in reqs if not (root / sub).exists()]
        ready = root.exists() and len(missing) == 0
        report[name] = {
            "ready": ready,
            "path": str(root),
            "missing_subdirs": missing,
            "license": DATASET_GUIDANCE[name]["license"],
            "access": DATASET_GUIDANCE[name]["access"],
        }
    return report


def _iter_images(directory: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _assert_identity_disjoint(buckets: dict[str, Iterable[ReIDRecord]]) -> None:
    """Guarantee zero person identity overlap across train, val, and test partitions."""
    pid_sets = {name: {r.pid for r in recs} for name, recs in buckets.items() if recs}
    names = list(pid_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = pid_sets[names[i]] & pid_sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"Identity leakage between '{names[i]}' and '{names[j]}': {len(overlap)} shared IDs"
                )


def load_prcc_splits(
    prcc_root: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[ReIDRecord]]:
    """
    Load PRCC RGB splits keeping train, val, and test person identities strictly disjoint.
    Cameras A & B share the same outfit (cloth_id=0); Camera C captures outfit change (cloth_id=1).
    """
    rgb_root = prcc_root / "rgb"
    train_dir = rgb_root / "train"
    val_dir = rgb_root / "val"
    test_root = rgb_root / "test"
    if not train_dir.exists() or not (test_root / "A").exists() or not (test_root / "C").exists():
        raise FileNotFoundError(f"Invalid PRCC layout under {prcc_root}; expected rgb/train and rgb/test/{{A,B,C}}")

    def _parse_prcc_train_dir(base: Path, split_label: str) -> list[ReIDRecord]:
        items: list[ReIDRecord] = []
        for pid_dir in sorted(d for d in base.iterdir() if d.is_dir()):
            pid = f"prcc_{pid_dir.name}"
            for img_p in _iter_images(pid_dir):
                cam_match = re.match(r"^([ABCabc])_", img_p.name)
                cam = cam_match.group(1).upper() if cam_match else "U"
                cloth = 1 if cam == "C" else 0
                items.append(ReIDRecord(path=img_p, pid=pid, cloth_id=cloth, cam_id=cam, split=split_label))
        return items

    raw_train = _parse_prcc_train_dir(train_dir, "train")
    if val_dir.exists() and any(val_dir.iterdir()):
        train_recs = raw_train
        val_recs = _parse_prcc_train_dir(val_dir, "val")
    else:
        all_train_pids = sorted({r.pid for r in raw_train})
        rng = random.Random(seed)
        rng.shuffle(all_train_pids)
        n_val = max(1, int(len(all_train_pids) * val_ratio))
        val_pids = set(all_train_pids[:n_val])
        train_recs = [r for r in raw_train if r.pid not in val_pids]
        val_recs = [ReIDRecord(r.path, r.pid, r.cloth_id, r.cam_id, "val") for r in raw_train if r.pid in val_pids]

    test_a: list[ReIDRecord] = []
    test_b: list[ReIDRecord] = []
    test_c: list[ReIDRecord] = []
    for cam_name, bucket in [("A", test_a), ("B", test_b), ("C", test_c)]:
        cam_dir = test_root / cam_name
        if not cam_dir.exists():
            continue
        for pid_dir in sorted(d for d in cam_dir.iterdir() if d.is_dir()):
            pid = f"prcc_{pid_dir.name}"
            cloth = 1 if cam_name == "C" else 0
            for img_p in _iter_images(pid_dir):
                bucket.append(ReIDRecord(path=img_p, pid=pid, cloth_id=cloth, cam_id=cam_name, split=f"test_{cam_name}"))

    _assert_identity_disjoint({"train": train_recs, "val": val_recs, "test": test_a + test_b + test_c})
    return {
        "train": train_recs,
        "val": val_recs,
        "test_A": test_a,
        "test_B": test_b,
        "test_C": test_c,
    }


def _parse_ltcc_filename(filename: str) -> tuple[str, int, str] | None:
    """Parse '<pid>_<cloth>_c<cam>_<frame>.png', ignoring distractor '-1' IDs."""
    parts = Path(filename).stem.split("_")
    if len(parts) < 3:
        return None
    try:
        pid_int = int(parts[0])
        cloth_int = int(parts[1])
    except ValueError:
        return None
    if pid_int < 0:
        return None
    cam_tok = parts[2].lower()
    cam = cam_tok[1:] if cam_tok.startswith("c") else cam_tok
    return f"ltcc_{pid_int:04d}", cloth_int, f"c{cam}"


def load_ltcc_splits(
    ltcc_root: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[ReIDRecord]]:
    """
    Load LTCC splits keeping train, val, and test (query + gallery) person IDs disjoint.
    """
    for sub in ("train", "query", "test"):
        if not (ltcc_root / sub).exists():
            raise FileNotFoundError(f"Invalid LTCC layout under {ltcc_root}; missing '{sub}'")

    def _collect(sub: str, split_name: str) -> list[ReIDRecord]:
        out: list[ReIDRecord] = []
        for p in _iter_images(ltcc_root / sub):
            parsed = _parse_ltcc_filename(p.name)
            if parsed is None:
                continue
            pid, cloth, cam = parsed
            out.append(ReIDRecord(path=p, pid=pid, cloth_id=cloth, cam_id=cam, split=split_name))
        return out

    raw_train = _collect("train", "train")
    train_pids = sorted({r.pid for r in raw_train})
    rng = random.Random(seed)
    rng.shuffle(train_pids)
    n_val = max(1, int(len(train_pids) * val_ratio))
    val_pids = set(train_pids[:n_val])
    train_recs = [r for r in raw_train if r.pid not in val_pids]
    val_recs = [ReIDRecord(r.path, r.pid, r.cloth_id, r.cam_id, "val") for r in raw_train if r.pid in val_pids]

    query_recs = _collect("query", "query")
    gallery_recs = _collect("test", "gallery")

    _assert_identity_disjoint({"train": train_recs, "val": val_recs, "test": query_recs + gallery_recs})
    return {
        "train": train_recs,
        "val": val_recs,
        "query": query_recs,
        "gallery": gallery_recs,
    }


def build_cross_clothing_pairs(
    records: list[ReIDRecord],
    max_pos_same_cloth: int = 1500,
    max_pos_diff_cloth: int = 2000,
    max_neg_diff_id: int = 3500,
    seed: int = 42,
) -> dict[str, list[tuple[ReIDRecord, ReIDRecord, int]]]:
    """
    Construct controlled evaluation pair subsets strictly from `records` without ID leakage:
      - cat_A_same_cloth: (same pid, same cloth, label=1)
      - cat_B_diff_cloth: (same pid, diff cloth, label=1)
      - cat_F_diff_id_negatives: (diff pid, label=0)
    """
    rng = random.Random(seed)
    by_pid: dict[str, list[ReIDRecord]] = {}
    for r in records:
        by_pid.setdefault(r.pid, []).append(r)

    same_cloth: list[tuple[ReIDRecord, ReIDRecord, int]] = []
    diff_cloth: list[tuple[ReIDRecord, ReIDRecord, int]] = []
    for pid, items in sorted(by_pid.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a.cloth_id == b.cloth_id:
                    same_cloth.append((a, b, 1))
                else:
                    diff_cloth.append((a, b, 1))

    rng.shuffle(same_cloth)
    rng.shuffle(diff_cloth)
    same_cloth = same_cloth[:max_pos_same_cloth]
    diff_cloth = diff_cloth[:max_pos_diff_cloth]

    pids = sorted(by_pid.keys())
    negatives: list[tuple[ReIDRecord, ReIDRecord, int]] = []
    seen_neg: set[tuple[str, str]] = set()
    attempts = 0
    while len(negatives) < max_neg_diff_id and len(pids) >= 2 and attempts < max_neg_diff_id * 15:
        attempts += 1
        pa, pb = rng.sample(pids, 2)
        ra = rng.choice(by_pid[pa])
        rb = rng.choice(by_pid[pb])
        key = (str(ra.path), str(rb.path))
        if key not in seen_neg:
            seen_neg.add(key)
            negatives.append((ra, rb, 0))

    return {
        "cat_A_same_cloth": same_cloth,
        "cat_B_diff_cloth": diff_cloth,
        "cat_F_diff_id_negatives": negatives,
    }


def load_resized_hwc(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


class CIPersonDataset(Dataset):
    """Tensor dataset returning normalized (3, 160, 60) image, person_idx, cloth_idx."""

    def __init__(self, records: list[ReIDRecord], pid_map: dict[str, int], cloth_map: dict[tuple[str, int], int]):
        self.records = records
        self.pid_map = pid_map
        self.cloth_map = cloth_map

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        rec = self.records[idx]
        hwc = load_resized_hwc(rec.path).astype(np.float32) / 127.5 - 1.0
        ten = torch.from_numpy(np.transpose(hwc, (2, 0, 1)))
        return ten, self.pid_map[rec.pid], self.cloth_map[(rec.pid, rec.cloth_id)]
