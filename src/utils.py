"""Utility functions for image preprocessing and prediction formatting."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import tensorflow as tf


def load_class_names(class_names_path: str) -> List[str]:
    """Load class names from JSON file."""
    with open(class_names_path, "r") as f:
        return json.load(f)


def load_class_names_from_path(data_dir: str) -> List[str]:
    """Load class names from data directory structure."""
    data_path = Path(data_dir)
    class_names = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    return class_names


def preprocess_image(image_path: str, img_size: int = 224) -> np.ndarray:
    """
    Preprocess image for model prediction.

    Args:
        image_path: Path to image file
        img_size: Target image size

    Returns:
        Preprocessed image array
    """
    image = Image.open(image_path).convert("RGB")
    image = image.resize((img_size, img_size))
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)


def preprocess_image_from_bytes(image_bytes: bytes, img_size: int = 224) -> np.ndarray:
    """
    Preprocess image from bytes for model prediction.

    Args:
        image_bytes: Image data as bytes
        img_size: Target image size

    Returns:
        Preprocessed image array
    """
    image = Image.open(image_bytes).convert("RGB")
    image = image.resize((img_size, img_size))
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)


def to_probabilities(predictions: np.ndarray) -> Dict[str, float]:
    """
    Convert model predictions to probability dict.

    Args:
        predictions: Model prediction array

    Returns:
        Dictionary with class probabilities
    """
    return {f"class_{i}": float(pred) for i, pred in enumerate(predictions[0])}


def format_prediction(
    predicted_class: str,
    confidence: float,
    all_probabilities: Dict[str, float],
) -> Dict:
    """
    Format prediction results.

    Args:
        predicted_class: Name of predicted disease
        confidence: Confidence score (0-1)
        all_probabilities: Probabilities for all classes

    Returns:
        Formatted prediction dictionary
    """
    return {
        "predicted_class": predicted_class,
        "confidence": float(confidence),
        "all_probabilities": {
            k: float(v) for k, v in all_probabilities.items()
        },
    }


def get_image_dimensions(image_path: str) -> tuple:
    """Get original image dimensions."""
    image = Image.open(image_path)
    return image.size