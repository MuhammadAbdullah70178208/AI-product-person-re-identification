"""
Dataset loader and identity-disjoint splitter for CUHK03 pairs.csv.

Important: Person Re-ID splits MUST be disjoint by person identity so that
the same person never appears in both training and test/validation sets.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


IMG_WIDTH = 60
IMG_HEIGHT = 160


def extract_person_id(filename: str) -> str:
    """CUHK03 filenames follow '<cam_pair>_<pid>_<cam>_<idx>.png', e.g. '1_001_1_01.png'."""
    parts = filename.split("_")
    return f"{parts[0]}_{parts[1]}"


def _balance_negatives_within_split(
    split_df: pd.DataFrame,
    allowed_ids: set[str],
    all_images_by_id: dict[str, list[str]],
    rng: random.Random,
) -> pd.DataFrame:
    """
    Because pairs.csv generates random cross-ID negatives across the entire dataset,
    an identity-disjoint 10% val/test subset only retains ~1% of cross-ID negatives.
    Top up negatives strictly from distinct identities inside `allowed_ids` so
    val and test sets remain 50/50 balanced without any identity leakage.
    """
    pos_count = int((split_df["label"] == 1).sum())
    neg_count = int((split_df["label"] == 0).sum())
    needed = pos_count - neg_count
    if needed <= 0:
        return split_df

    ids_list = sorted(i for i in allowed_ids if i in all_images_by_id and len(all_images_by_id[i]) > 0)
    existing_pairs = set(zip(split_df["image1"], split_df["image2"]))
    extra_rows = []
    attempts = 0
    max_attempts = needed * 20
    while len(extra_rows) < needed and attempts < max_attempts:
        attempts += 1
        id_a, id_b = rng.sample(ids_list, 2)
        im_a = rng.choice(all_images_by_id[id_a])
        im_b = rng.choice(all_images_by_id[id_b])
        if (im_a, im_b) in existing_pairs or (im_b, im_a) in existing_pairs:
            continue
        existing_pairs.add((im_a, im_b))
        extra_rows.append({"image1": im_a, "image2": im_b, "label": 0, "id1": id_a, "id2": id_b})

    if not extra_rows:
        return split_df
    return pd.concat([split_df, pd.DataFrame(extra_rows)], ignore_index=True)


def build_identity_splits(
    pairs_csv: str | Path,
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> dict[str, pd.DataFrame]:
    """
    Split pairs.csv into train/val/test with strictly disjoint person identities.
    Pairs whose two images belong to different split buckets are dropped to prevent leakage,
    and val/test negative pairs are balanced 50/50 strictly within each bucket's IDs.
    """
    df = pd.read_csv(pairs_csv)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df["id1"] = df["image1"].map(extract_person_id)
    df["id2"] = df["image2"].map(extract_person_id)

    all_images_by_id: dict[str, set[str]] = {}
    for col_im, col_id in [("image1", "id1"), ("image2", "id2")]:
        for im, pid in zip(df[col_im], df[col_id]):
            all_images_by_id.setdefault(pid, set()).add(im)
    images_by_id_list = {pid: sorted(ims) for pid, ims in all_images_by_id.items()}

    all_ids = sorted(all_images_by_id.keys())
    rng = random.Random(seed)
    rng.shuffle(all_ids)

    n_total = len(all_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = set(all_ids[:n_train])
    val_ids = set(all_ids[n_train : n_train + n_val])
    test_ids = set(all_ids[n_train + n_val :])

    train_df = df[df["id1"].isin(train_ids) & df["id2"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["id1"].isin(val_ids) & df["id2"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["id1"].isin(test_ids) & df["id2"].isin(test_ids)].reset_index(drop=True)

    val_df = _balance_negatives_within_split(val_df, val_ids, images_by_id_list, rng)
    test_df = _balance_negatives_within_split(test_df, test_ids, images_by_id_list, rng)

    return {"train": train_df, "val": val_df, "test": test_df}


def extract_camera_id(filename: str) -> str:
    """CUHK03 filenames follow '<cam_pair>_<pid>_<cam>_<idx>.png'."""
    parts = filename.split("_")
    return parts[2] if len(parts) > 2 else "0"


def build_query_gallery_split(
    split_df: pd.DataFrame,
    max_ids: int = 0,
    seed: int = 42,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """
    Build cross-view (when available) Query and Gallery lists from an unseen split DataFrame.
    Returns (queries, gallery) where each item is (filename, person_id, camera_id).
    """
    imgs_by_id: dict[str, set[str]] = {}
    for col_im, col_id in [("image1", "id1"), ("image2", "id2")]:
        for im, pid in zip(split_df["image1" if col_im == "image1" else "image2"], split_df[col_id]):
            imgs_by_id.setdefault(str(pid), set()).add(str(im))

    rng = random.Random(seed)
    eligible_ids = sorted(pid for pid, imgs in imgs_by_id.items() if len(imgs) >= 2)
    if max_ids > 0 and len(eligible_ids) > max_ids:
        rng.shuffle(eligible_ids)
        eligible_ids = sorted(eligible_ids[:max_ids])

    queries: list[tuple[str, str, str]] = []
    gallery: list[tuple[str, str, str]] = []
    for pid in eligible_ids:
        imgs = sorted(imgs_by_id[pid])
        by_cam: dict[str, list[str]] = {}
        for im in imgs:
            by_cam.setdefault(extract_camera_id(im), []).append(im)

        if len(by_cam) >= 2:
            cams = sorted(by_cam.keys())
            q_im = rng.choice(by_cam[cams[0]])
            g_ims = [im for c in cams[1:] for im in by_cam[c]]
        else:
            q_im = imgs[0]
            g_ims = imgs[1:]

        queries.append((q_im, pid, extract_camera_id(q_im)))
        for g_im in g_ims:
            gallery.append((g_im, pid, extract_camera_id(g_im)))

    return queries, gallery


def load_image_uint8(path: Path) -> np.ndarray:
    """Load RGB image resized to (H=160, W=60) as uint8 HWC numpy array."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def preload_image_cache(
    filenames: list[str],
    images_dir: Path,
) -> dict[str, np.ndarray]:
    """
    Preload and resize all unique images into RAM so training avoids repeated PNG decoding.
    """
    unique_names = sorted(set(filenames))
    arr = np.empty((len(unique_names), IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
    for i, name in enumerate(unique_names):
        arr[i] = load_image_uint8(images_dir / name)

    return {name: arr[i] for i, name in enumerate(unique_names)}


def augment_translation_and_flip(img_hwc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Section 6.1 augmentation: random 2D translation in [-0.05H, 0.05H] x [-0.05W, 0.05W]
    (+-8 px vertically, +-3 px horizontally) and 50% horizontal flip.
    """
    h, w, _ = img_hwc.shape
    dy = int(rng.integers(-8, 9))
    dx = int(rng.integers(-3, 4))

    shifted = np.zeros_like(img_hwc)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    shifted[dst_y0:dst_y1, dst_x0:dst_x1] = img_hwc[src_y0:src_y1, src_x0:src_x1]

    if rng.random() < 0.5:
        shifted = shifted[:, ::-1, :].copy()
    return shifted


class CUHK03PairsDataset(Dataset):
    """PyTorch Dataset yielding (img1_tensor, img2_tensor, label) pairs."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_cache: dict[str, np.ndarray],
        augment: bool = False,
        seed: int = 42,
    ):
        self.img1_names = df["image1"].tolist()
        self.img2_names = df["image2"].tolist()
        self.labels = df["label"].astype(np.int64).tolist()
        self.cache = image_cache
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def _to_tensor(self, img_hwc: np.ndarray) -> torch.Tensor:
        if self.augment:
            img_hwc = augment_translation_and_flip(img_hwc, self.rng)
        # Normalize to [-1.0, 1.0] to mirror browser canvas preprocessing
        arr = img_hwc.astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(np.transpose(arr, (2, 0, 1)))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t1 = self._to_tensor(self.cache[self.img1_names[idx]])
        t2 = self._to_tensor(self.cache[self.img2_names[idx]])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return t1, t2, y
