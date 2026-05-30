# Plant Disease Detector

A comprehensive AI pipeline for detecting plant leaf diseases using deep learning (EfficientNet-based transfer learning), Grad-CAM explainability, and a Flask deployment API.

## Project Overview

- **Task**: Classify plant leaf images into disease categories (and healthy class).
- **Explainability**: Provide Grad-CAM heatmaps for insights into model focus.
- **Deployment**: Serve predictions through a Flask REST API.

## Repository Structure

```
plant_disease_detector/
├── data/
│   └── plant_village/             # Place dataset here (folders per class)
├── notebooks/
│   └── train_model.ipynb          # Optional exploratory/training notebook
├── src/
│   ├── train_plant_disease.py     # Training & evaluation pipeline
│   ├── gradcam_util.py            # Grad-CAM utilities
│   └── utils.py                   # Helper functions (data, metrics, plots)
├── gradcam_results/               # Saved Grad-CAM outputs
├── artifacts/                     # Trained models, history plots, reports
├── app.py                         # Flask API for inference
├── requirements.txt               # Dependencies
└── README.md                      # Project instructions
```

## Dataset

- **Recommended**: [PlantVillage Dataset](https://plantvillage.psu.edu/)
- **Structure**: Each subfolder represents a class label.
- **Placement**: Download and unzip into `data/plant_village/`.
- **Alternative**: You can plug in any dataset matching the folder-per-class layout.

## Quick Start

1. **Create & activate virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   ```
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Prepare dataset**
   - Place PlantVillage (or similar) in `data/plant_village/`.
4. **Train model**
   ```bash
   python src/train_plant_disease.py \
       --data_dir data/plant_village \
       --epochs 30 \
       --batch_size 32 \
       --output_dir artifacts
   ```
5. **Run API**
   ```bash
   flask --app app.py run
   ```
6. **Predict via API**
   ```bash
   curl -X POST -F "image=@sample_leaf.jpg" http://localhost:5000/predict
   ```

## Training Script Features

- EfficientNetB0 backbone with two-phase training (head-only then fine-tuning).
- Extensive data augmentation and `tf.data` optimizations.
- Metrics reporting: accuracy, precision, recall, F1-score.
- Confusion matrix and training curves saved to `artifacts/`.
- Model exports: `.h5`, SavedModel, optional TFLite.

## Explainability

- Grad-CAM overlays generated via `src/gradcam_util.py`.
- Heatmaps can be produced during inference (`/gradcam` endpoint) or offline.

## Flask API

- `POST /predict`: returns predicted class, confidence, and per-class probabilities.
- Optional `POST /gradcam`: returns Grad-CAM visualization (base64-encoded image).
- Configurable model path and preprocessing to match training pipeline.

## Optional Enhancements

- Implement Streamlit dashboard for visualization.
- Add notification system when confidence is low.
- Enable webcam-based real-time detection.
- Automate re-training when new labeled data arrives.

## Attribution

If you use the PlantVillage dataset, include the citation:

> Dataset: PlantVillage — Open Source Plant Disease Images Dataset (https://plantvillage.psu.edu/).

## License

Include licensing terms here (e.g., MIT License) once finalized.