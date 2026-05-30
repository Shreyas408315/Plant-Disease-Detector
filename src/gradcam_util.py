"""Grad-CAM visualization for model explainability."""

import io
import base64
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
import cv2


def get_last_conv_layer(model: tf.keras.Model) -> str:
    """Get the name of the last convolutional layer."""
    for layer in reversed(model.layers):
        if "conv" in layer.name.lower():
            return layer.name
    return None


def generate_gradcam(
    model: tf.keras.Model,
    image: np.ndarray,
    class_index: int,
    last_conv_layer_name: str = None,
) -> np.ndarray:
    """
    Generate Grad-CAM heatmap.

    Args:
        model: Trained model
        image: Input image (normalized, batch size 1)
        class_index: Index of target class
        last_conv_layer_name: Name of last convolutional layer

    Returns:
        Grad-CAM heatmap
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = get_last_conv_layer(model)

    # Create a model that outputs the last conv layer and predictions
    last_conv_layer = model.get_layer(last_conv_layer_name)
    last_conv_layer_model = tf.keras.Model(
        [model.inputs],
        [last_conv_layer.output, model.output],
    )

    # Use GradientTape to compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = last_conv_layer_model(image)
        class_channel = predictions[:, class_index]

    # Compute gradients of class_channel w.r.t. conv_outputs
    grads = tape.gradient(class_channel, conv_outputs)

    # Compute weights (average pooling of gradients)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply conv_outputs by weights and sum
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap, axis=-1)

    # Normalize heatmap
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.math.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()


def overlay_gradcam(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image.

    Args:
        original_image: Original image (0-255 range)
        heatmap: Grad-CAM heatmap (0-1 range)
        alpha: Transparency factor for heatmap

    Returns:
        Overlaid image
    """
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(
        heatmap,
        (original_image.shape[1], original_image.shape[0]),
    )

    # Convert heatmap to 0-255 range
    heatmap_colored = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    # Convert BGR to RGB
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Overlay
    overlay = cv2.addWeighted(
        original_image.astype(np.uint8),
        1 - alpha,
        heatmap_rgb,
        alpha,
        0,
    )

    return overlay


def generate_gradcam_response(
    model: tf.keras.Model,
    image: np.ndarray,
    original_image: np.ndarray,
    class_index: int,
) -> dict:
    """
    Generate complete Grad-CAM response with base64 encoded image.

    Args:
        model: Trained model
        image: Preprocessed image (0-1 range, batch size 1)
        original_image: Original image (0-255 range)
        class_index: Index of predicted class

    Returns:
        Dictionary with base64 encoded Grad-CAM overlay
    """
    # Generate Grad-CAM
    heatmap = generate_gradcam(model, image, class_index)

    # Overlay on original image
    overlay = overlay_gradcam(original_image, heatmap, alpha=0.4)

    # Convert to PIL Image
    overlay_pil = Image.fromarray(overlay.astype(np.uint8))

    # Convert to base64
    buffer = io.BytesIO()
    overlay_pil.save(buffer, format="PNG")
    buffer.seek(0)
    base64_str = base64.b64encode(buffer.getvalue()).decode()

    return {"heatmap_base64": base64_str}