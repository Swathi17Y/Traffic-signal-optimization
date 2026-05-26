"""
CNN Training Pipeline
=====================
Trains the traffic density CNN on the synthetic dataset.
Saves: model weights, training history, accuracy/loss plots.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from cnn_model import build_traffic_density_cnn, compile_model, CLASS_NAMES, IMG_SIZE

#  Paths 
BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

#  Hyperparameters 
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.001


def create_data_generators():
    """Create training and validation data generators with augmentation."""

    # Training generator with simple augmentation (no flips to keep layout consistent)
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        brightness_range=[0.95, 1.05]
    )

    # Validation and Test generators (no augmentation, just rescale)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    print(" Loading training data...")
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=True
    )

    print(" Loading validation data...")
    val_gen = val_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, "val"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    print(" Loading test data...")
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def train_model():
    """Train the CNN and save results."""
    print("=" * 60)
    print("  CNN Training Pipeline  Traffic Density Classification")
    print("=" * 60)

    # Create data generators
    train_gen, val_gen, test_gen = create_data_generators()

    print(f"\n  Building model...")
    model = build_traffic_density_cnn()
    model = compile_model(model, learning_rate=LEARNING_RATE)
    model.summary()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(MODELS_DIR, "traffic_density_cnn.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # Train
    print(f"\n Training for {EPOCHS} epochs...")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Training samples: {train_gen.samples}")
    print(f"   Validation samples: {val_gen.samples}")
    print()

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate on test set
    print("\n Evaluating on test set...")
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"\n    Test Accuracy: {test_acc * 100:.2f}%")
    print(f"    Test Loss:     {test_loss:.4f}")

    # Save training history
    history_data = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'epochs_trained': len(history.history['accuracy']),
        'class_names': CLASS_NAMES,
    }

    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history_data, f, indent=2)
    print(f"\n Training history saved to {history_path}")

    # Plot training curves
    plot_training_curves(history)

    return model, history


def plot_training_curves(history):
    """Generate and save training accuracy and loss plots."""
    epochs_range = range(1, len(history.history['accuracy']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1a2e')

    # --- Accuracy Plot ---
    ax = axes[0]
    ax.set_facecolor('#16213e')
    ax.plot(epochs_range, history.history['accuracy'], 'o-', color='#00d2ff',
            linewidth=2, markersize=4, label='Training Accuracy')
    ax.plot(epochs_range, history.history['val_accuracy'], 's-', color='#ff6b6b',
            linewidth=2, markersize=4, label='Validation Accuracy')
    ax.set_title('Model Accuracy', fontsize=14, color='white', fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11, color='#cccccc')
    ax.set_ylabel('Accuracy', fontsize=11, color='#cccccc')
    ax.legend(facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    ax.tick_params(colors='#aaaaaa')
    ax.grid(True, alpha=0.2, color='#555')
    for spine in ax.spines.values():
        spine.set_color('#333')

    # --- Loss Plot ---
    ax = axes[1]
    ax.set_facecolor('#16213e')
    ax.plot(epochs_range, history.history['loss'], 'o-', color='#00d2ff',
            linewidth=2, markersize=4, label='Training Loss')
    ax.plot(epochs_range, history.history['val_loss'], 's-', color='#ff6b6b',
            linewidth=2, markersize=4, label='Validation Loss')
    ax.set_title('Model Loss', fontsize=14, color='white', fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11, color='#cccccc')
    ax.set_ylabel('Loss', fontsize=11, color='#cccccc')
    ax.legend(facecolor='#1a1a2e', edgecolor='#333', labelcolor='white')
    ax.tick_params(colors='#aaaaaa')
    ax.grid(True, alpha=0.2, color='#555')
    for spine in ax.spines.values():
        spine.set_color('#333')

    plt.tight_layout()

    # Save accuracy plot
    acc_path = os.path.join(RESULTS_DIR, "training_accuracy.png")
    fig.savefig(acc_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print(f" Accuracy plot saved to {acc_path}")

    # Save loss plot separately too
    loss_path = os.path.join(RESULTS_DIR, "training_loss.png")
    fig.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print(f" Loss plot saved to {loss_path}")

    plt.close()


if __name__ == "__main__":
    train_model()
