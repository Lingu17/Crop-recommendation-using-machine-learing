"""Crop recommendation from soil nutrients and climate."""

from .data import FEATURES, load_dataset
from .model import CropRecommender

__all__ = ["FEATURES", "load_dataset", "CropRecommender"]
