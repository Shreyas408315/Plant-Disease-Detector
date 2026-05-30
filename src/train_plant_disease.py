"""Complete training script for plant disease detection using transfer learning.
Includes data preprocessing, model training, evaluation, and model saving.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Tuple, List

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class PlantDiseaseTrainer:
    """Trainer class for plant disease detection model."""

    def __init__(
        self,
        data_dir: str,
        output_dir: str = "artifacts",
        img_size: int = 224,
        batch_size: int = 32,
        use_resnet: bool = False,
    ):
        """
        Initialize the trainer.

        Args:
            data_dir: Path to dataset directory with disease folders
            output_dir: Directory to save model and artifacts
            img_size: Image size for model input
            batch_size: Batch size for training
            use_resnet: Use ResNet50 instead of EfficientNetB0
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.img_size = img_size
        self.batch_size = batch_size
        self.use_resnet = use_resnet

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # Initialize variables
        self.model = None
        self.history = None
        self.class_names = None
        self.num_classes = None
        self.train_dataset = None
        self.val_dataset = None

    def load_and_preprocess_data(self) -> Tuple:
        """Load and preprocess data using ImageDataGenerator."""
        print(f"Loading data from {self.data_dir}")

        # Data augmentation for training
        # Put `validation_split` in the ImageDataGenerator so older Keras versions
        # can create training/validation subsets via `subset` in flow_from_directory.
        split = 0.2

        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.1,
            brightness_range=[0.85, 1.15],
            fill_mode="nearest",
            validation_split=split,
        )

        # Only rescaling for validation (use same split value)
        val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=split)

        # Load data with an explicit train/validation split so the two sets are distinct
        # Use the same `validation_split` and `seed` so splitting is reproducible.
        split = 0.2

        train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode="categorical",
            subset="training",
            seed=42,
        )

        # Validation generator - do not apply heavy augmentation here
        val_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode="categorical",
            subset="validation",
            seed=42,
        )

        # Get class names
        self.class_names = sorted(train_generator.class_indices.keys())
        self.num_classes = len(self.class_names)

        print(f"Number of classes: {self.num_classes}")
        print(f"Classes: {self.class_names}")
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {val_generator.samples}")

        # Validate dataset
        if self.num_classes < 2:
            raise ValueError(
                f"Error: Found only {self.num_classes} class(es). "
                "Please ensure your data directory contains at least 2 disease classes."
            )

        # Save class names for later use
        class_names_path = self.output_dir / "class_names.json"
        with open(class_names_path, "w") as f:
            json.dump(self.class_names, f)
        print(f"✓ Class names saved to {class_names_path}")

        return train_generator, val_generator

    def build_model(self) -> Tuple:
        """Build transfer learning model using EfficientNetB0 or ResNet50."""
        if self.use_resnet:
            print("Building model with ResNet50...")
            base_model = ResNet50(
                input_shape=(self.img_size, self.img_size, 3),
                include_top=False,
                weights="imagenet",
            )
        else:
            print("Building model with EfficientNetB0...")
            try:
                # Try to load EfficientNetB0 with proper settings
                base_model = EfficientNetB0(
                    input_shape=(self.img_size, self.img_size, 3),
                    include_top=False,
                    weights=None,  # Load without pretrained weights first
                )
                # Try to load weights separately
                try:
                    base_model.load_weights(
                        'https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5'
                    )
                    print("✓ Pretrained weights loaded successfully")
                except Exception as e:
                    print(f"⚠ Could not load pretrained weights: {e}")
                    print("  Training from scratch instead...")
            except Exception as e:
                print(f"⚠ EfficientNetB0 failed: {e}")
                print("  Falling back to ResNet50...")
                self.use_resnet = True
                base_model = ResNet50(
                    input_shape=(self.img_size, self.img_size, 3),
                    include_top=False,
                    weights="imagenet",
                )

        # Freeze base model initially
        base_model.trainable = False

        # Multi-class classification with categorical cross-entropy
        output_units = self.num_classes
        activation = "softmax"
        loss = keras.losses.CategoricalCrossentropy()

        print(f"Using {activation} activation with {output_units} output unit(s)")
        print(f"Using CategoricalCrossentropy loss function")

        # Build model
        model = models.Sequential([
            layers.Input(shape=(self.img_size, self.img_size, 3)),
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(output_units, activation=activation),
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss=loss,
            metrics=["accuracy"],
        )

        print(model.summary())
        return model, base_model

    def train_model(
        self,
        train_generator,
        val_generator,
        epochs: int = 25,
    ):
        """Train the model in two phases: head-only and fine-tuning."""
        self.model, base_model = self.build_model()

        print("\n" + "=" * 50)
        print("PHASE 1: Training head only (frozen base)")
        print("=" * 50)

        # Phase 1: Train only the head
        callbacks_phase1 = [
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1,
            ),
            ModelCheckpoint(
                self.output_dir / "best_model_phase1.h5",
                monitor="val_accuracy",
                save_best_only=True,
                verbose=0,
            ),
        ]

        history_phase1 = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs // 2,
            callbacks=callbacks_phase1,
            verbose=1,
        )

        print("\n" + "=" * 50)
        print("PHASE 2: Fine-tuning (unfroze last 100 layers)")
        print("=" * 50)

        # Phase 2: Unfreeze last 100 layers and fine-tune
        base_model.trainable = True
        for layer in base_model.layers[:-100]:
            layer.trainable = False

        # Count trainable layers
        trainable_layers = sum(1 for layer in base_model.layers if layer.trainable)
        print(f"Fine-tuning {trainable_layers} layers...")

        # Compile with lower learning rate
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss=keras.losses.CategoricalCrossentropy(),
            metrics=["accuracy"],
        )

        callbacks_phase2 = [
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-9,
                verbose=1,
            ),
            ModelCheckpoint(
                self.output_dir / "best_model_phase2.h5",
                monitor="val_accuracy",
                save_best_only=True,
                verbose=0,
            ),
        ]

        history_phase2 = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs // 2,
            callbacks=callbacks_phase2,
            verbose=1,
        )

        # Combine histories
        self.history = {
            "loss": history_phase1.history["loss"] + history_phase2.history["loss"],
            "accuracy": history_phase1.history["accuracy"] + history_phase2.history["accuracy"],
            "val_loss": history_phase1.history["val_loss"] + history_phase2.history["val_loss"],
            "val_accuracy": history_phase1.history["val_accuracy"] + history_phase2.history["val_accuracy"],
        }

        print("\n✓ Training completed!")

    def evaluate_model(self, val_generator):
        """Evaluate model on validation set and generate metrics."""
        print("\n" + "=" * 50)
        print("EVALUATING MODEL")
        print("=" * 50)

        # Get predictions
        val_predictions = self.model.predict(val_generator, verbose=0)

        # Multi-class: predicted class index per sample
        val_pred_classes = np.argmax(val_predictions, axis=1)

        # DirectoryIterator `.classes` is a 1D array of integer class indices
        # use it directly as the true labels
        val_true_classes = np.array(val_generator.classes)

        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            val_true_classes,
            val_pred_classes,
            target_names=self.class_names,
        ))

        # Confusion matrix
        cm = confusion_matrix(val_true_classes, val_pred_classes)
        self._plot_confusion_matrix(cm)

        # Calculate metrics
        accuracy = np.mean(val_pred_classes == val_true_classes)
        print(f"\n✓ Validation Accuracy: {accuracy:.4f}")

        return val_predictions, val_true_classes

    def _plot_confusion_matrix(self, cm):
        """Plot and save confusion matrix."""
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={"label": "Count"},
        )
        plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
        plt.xlabel("Predicted", fontsize=12)
        plt.ylabel("True", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        cm_path = self.output_dir / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=150, bbox_inches="tight")
        print(f"✓ Confusion matrix saved to {cm_path}")
        plt.close()

    def plot_training_history(self):
        """Plot and save training history."""
        if self.history is None:
            print("No training history found!")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy
        axes[0].plot(self.history["accuracy"], label="Train Accuracy", linewidth=2)
        axes[0].plot(self.history["val_accuracy"], label="Val Accuracy", linewidth=2)
        axes[0].set_xlabel("Epoch", fontsize=12)
        axes[0].set_ylabel("Accuracy", fontsize=12)
        axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss
        axes[1].plot(self.history["loss"], label="Train Loss", linewidth=2)
        axes[1].plot(self.history["val_loss"], label="Val Loss", linewidth=2)
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_ylabel("Loss", fontsize=12)
        axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        history_path = self.output_dir / "training_history.png"
        plt.savefig(history_path, dpi=150, bbox_inches="tight")
        print(f"✓ Training history saved to {history_path}")
        plt.close()

    def save_model(self):
        """Save trained model in multiple formats."""
        if self.model is None:
            print("No model to save!")
            return

        # Save as H5
        h5_path = self.output_dir / "plant_disease_model.h5"
        self.model.save(h5_path)
        print(f"✓ Model saved as H5 to {h5_path}")

        # Save as Keras format (.keras)
        keras_path = self.output_dir / "plant_disease_model.keras"
        self.model.save(keras_path)
        print(f"✓ Model saved as Keras format to {keras_path}")

        # Save model config
        model_config = {
            "img_size": self.img_size,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "architecture": "ResNet50" if self.use_resnet else "EfficientNetB0",
        }
        config_path = self.output_dir / "model_config.json"
        with open(config_path, "w") as f:
            json.dump(model_config, f, indent=2)
        print(f"✓ Model config saved to {config_path}")

    def run(self, epochs: int = 25):
        """Run complete training pipeline."""
        print("Starting Plant Disease Detection Model Training")
        print("=" * 50)

        # Load data
        train_gen, val_gen = self.load_and_preprocess_data()

        # Train model
        self.train_model(train_gen, val_gen, epochs=epochs)

        # Evaluate
        self.evaluate_model(val_gen)

        # Plot history
        self.plot_training_history()

        # Save model
        self.save_model()

        print("\n" + "=" * 50)
        print("✓ Training pipeline completed successfully!")
        print("=" * 50)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train plant disease detection model"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="artifacts",
        help="Directory to save model and artifacts",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=224,
        help="Image size for model input",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for training",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of epochs to train",
    )
    parser.add_argument(
        "--use_resnet",
        action="store_true",
        help="Use ResNet50 instead of EfficientNetB0",
    )

    args = parser.parse_args()

    trainer = PlantDiseaseTrainer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        use_resnet=args.use_resnet,
    )

    trainer.run(epochs=args.epochs)


if __name__ == "__main__":
    main()