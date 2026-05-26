"""
Model Evaluation & Metrics
===========================
Evaluates the trained CNN on the test set.
Generates: confusion matrix, classification report, sample predictions.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

from cnn_model import CLASS_NAMES, IMG_SIZE

#  Paths 
BASE_DIR = os.path.dirname(__file__)
TEST_DIR = os.path.join(BASE_DIR, "dataset", "test")
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_density_cnn.h5")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate_model():
    """Run full evaluation on the test set."""
    print("=" * 60)
    print("  CNN Model Evaluation  Traffic Density Classification")
    print("=" * 60)

    # Load model
    print("\n Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("    Model loaded successfully")

    # Load test data
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=32,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )

    # Predict
    print("\n Running predictions on test set...")
    predictions = model.predict(test_gen, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes

    # Classification report
    print("\n Classification Report:")
    print("-" * 55)
    report = classification_report(
        true_classes, predicted_classes,
        target_names=CLASS_NAMES,
        output_dict=True
    )
    report_text = classification_report(
        true_classes, predicted_classes,
        target_names=CLASS_NAMES
    )
    print(report_text)

    # Save classification report as JSON
    report_path = os.path.join(RESULTS_DIR, "classification_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n Classification report saved to {report_path}")

    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    plot_confusion_matrix(cm, CLASS_NAMES)

    # Sample predictions
    plot_sample_predictions(model, test_gen)

    # Summary
    accuracy = report['accuracy']
    print(f"\n{'=' * 60}")
    print(f"   EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Overall Accuracy: {accuracy * 100:.2f}%")
    for cls in CLASS_NAMES:
        p = report[cls]['precision'] * 100
        r = report[cls]['recall'] * 100
        f1 = report[cls]['f1-score'] * 100
        print(f"  {cls:12s}  P={p:5.1f}%  R={r:5.1f}%  F1={f1:5.1f}%")
    print(f"{'=' * 60}")

    return report


def plot_confusion_matrix(cm, class_names):
    """Generate and save a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(
        cm_normalized, annot=True, fmt='.2f', cmap='YlOrRd',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, linecolor='#333',
        cbar_kws={'label': 'Proportion'}
    )

    # Add raw counts as secondary annotation
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j + 0.5, i + 0.72, f"({cm[i][j]})",
                    ha='center', va='center', fontsize=7, color='#666')

    ax.set_title('Confusion Matrix', fontsize=14, color='white', fontweight='bold', pad=15)
    ax.set_xlabel('Predicted Label', fontsize=11, color='#cccccc')
    ax.set_ylabel('True Label', fontsize=11, color='#cccccc')
    ax.tick_params(colors='#aaaaaa')

    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print(f"\n Confusion matrix saved to {cm_path}")
    plt.close()


def plot_sample_predictions(model, test_gen):
    """Show sample predictions with true vs predicted labels."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.patch.set_facecolor('#1a1a2e')
    fig.suptitle('Sample Predictions', fontsize=16, color='white', fontweight='bold')

    # Get a batch
    test_gen.reset()
    images, labels = next(test_gen)

    predictions = model.predict(images[:10], verbose=0)

    for i in range(10):
        ax = axes[i // 5, i % 5]
        ax.imshow(images[i])
        ax.axis('off')

        true_label = CLASS_NAMES[np.argmax(labels[i])]
        pred_label = CLASS_NAMES[np.argmax(predictions[i])]
        confidence = np.max(predictions[i]) * 100

        color = '#00ff88' if true_label == pred_label else '#ff4444'
        ax.set_title(f"T: {true_label}\nP: {pred_label} ({confidence:.0f}%)",
                     fontsize=8, color=color, fontweight='bold')

    plt.tight_layout()
    sample_path = os.path.join(RESULTS_DIR, "sample_predictions.png")
    fig.savefig(sample_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print(f"  Sample predictions saved to {sample_path}")
    plt.close()


if __name__ == "__main__":
    evaluate_model()
