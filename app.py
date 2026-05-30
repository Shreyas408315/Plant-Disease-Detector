"""
Flask API for plant disease detection with Grad-CAM visualization.
Serves predictions and explainability features.
"""

import io
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
import tensorflow as tf

from src.gradcam_util import generate_gradcam_response
from src.utils import (
    format_prediction,
    load_class_names,
    preprocess_image_from_bytes,
)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configuration
DEFAULT_MODEL_DIR = Path("artifacts")
MODEL_PATH = DEFAULT_MODEL_DIR / "plant_disease_model.h5"
CLASS_NAMES_PATH = DEFAULT_MODEL_DIR / "class_names.json"
IMG_SIZE = 224

# Global variables
model = None
class_names = None


def load_model():
    """Load trained model from disk."""
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")


def load_classes():
    """Load class names from JSON file."""
    global class_names
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Class names file not found at {CLASS_NAMES_PATH}")
    class_names = load_class_names(CLASS_NAMES_PATH)
    print(f"Loaded {len(class_names)} classes: {class_names}")


@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok", "message": "Server is running"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict plant disease from uploaded image.

    Returns:
        JSON with predicted class, confidence, and all probabilities
    """
    if model is None or class_names is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        # Check if image is in request
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Read image
        image_bytes = io.BytesIO(image_file.read())

        # Preprocess image
        processed_image = preprocess_image_from_bytes(image_bytes, IMG_SIZE)

        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_index])
        predicted_class = class_names[predicted_class_index]

        # Create probabilities dictionary
        all_probabilities = {
            class_names[i]: float(predictions[0][i]) 
            for i in range(len(class_names))
        }

        # Sort by probability
        all_probabilities = dict(
            sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)
        )

        # Format response
        response = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "all_probabilities": all_probabilities,
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/gradcam", methods=["POST"])
def get_gradcam():
    """
    Generate Grad-CAM visualization for the uploaded image.

    Returns:
        JSON with base64 encoded Grad-CAM heatmap overlay
    """
    if model is None or class_names is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        # Check if image is in request
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Read image
        image_bytes = io.BytesIO(image_file.read())
        image_bytes.seek(0)

        # Load original image for overlay
        original_image = Image.open(image_bytes).convert("RGB")
        original_image_array = np.array(original_image)

        # Preprocess image
        image_bytes.seek(0)
        processed_image = preprocess_image_from_bytes(image_bytes, IMG_SIZE)

        # Get prediction
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_index = np.argmax(predictions[0])

        # Generate Grad-CAM
        gradcam_response = generate_gradcam_response(
            model,
            processed_image,
            original_image_array,
            predicted_class_index,
        )

        return jsonify(gradcam_response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/info", methods=["GET"])
def get_info():
    """Get model information."""
    if model is None or class_names is None:
        return jsonify({"error": "Model not loaded"}), 500

    return jsonify({
        "model_name": "Plant Disease Detector",
        "num_classes": len(class_names),
        "classes": class_names,
        "img_size": IMG_SIZE,
        "model_path": str(MODEL_PATH),
    })


@app.before_request
def setup():
    """Initialize model on first request."""
    if model is None:
        load_model()
        load_classes()


def main():
    """Run the Flask app."""
    print("Starting Plant Disease Detection API...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Class names path: {CLASS_NAMES_PATH}")
    print("=" * 50)

    load_model()
    load_classes()

    print("=" * 50)
    print("API is running on http://localhost:5000")
    print("Endpoints:")
    print("  GET  /health          - Health check")
    print("  GET  /info            - Model information")
    print("  POST /predict         - Make prediction")
    print("  POST /gradcam         - Generate Grad-CAM")
    print("=" * 50)

    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()