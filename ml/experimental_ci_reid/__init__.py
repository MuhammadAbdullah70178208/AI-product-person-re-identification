"""Isolated experimental Clothing-Invariant Re-ID (CI-ReID) research package."""

from .datasets import (
    inspect_dataset_availability,
    load_ltcc_splits,
    load_prcc_splits,
    build_cross_clothing_pairs,
)
from .model import CI_MobileNetV3Net, GradientReversalLayer

__all__ = [
    "CI_MobileNetV3Net",
    "GradientReversalLayer",
    "inspect_dataset_availability",
    "load_ltcc_splits",
    "load_prcc_splits",
    "build_cross_clothing_pairs",
]
