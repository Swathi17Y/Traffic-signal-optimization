"""
CNN Model for Traffic Density Classification
=============================================
Architecture: 3-layer CNN with BatchNorm and Dropout.
Input:  64643 RGB image of intersection
Output: 5 classes (empty, low, medium, high, congested)
"""

import tensorflow as tf
from tensorflow.keras import layers, models


# Class names in order (must match directory names)
CLASS_NAMES = ["empty", "low", "medium", "high", "congested"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 64


def build_traffic_density_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    """
    Build and return the traffic density classification CNN.

    Architecture (4-block CNN with SpatialDropout):
        Conv2D(32)  BatchNorm  ReLU  MaxPool  SpatialDropout
        Conv2D(64)  BatchNorm  ReLU  MaxPool  SpatialDropout
        Conv2D(128) BatchNorm  ReLU  MaxPool  SpatialDropout
        Conv2D(256) BatchNorm  ReLU  GlobalAvgPool
        Dense(256)  Dropout(0.5)
        Dense(128)  Dropout(0.3)
        Dense(5, softmax)
    """
    model = models.Sequential([
        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.SpatialDropout2D(0.1),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.SpatialDropout2D(0.15),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.SpatialDropout2D(0.2),

        # --- Block 4 ---
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),  # Reduces overfitting vs Flatten

        # --- Classifier Head ---
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax'),
    ])

    return model


def compile_model(model, learning_rate=0.001):
    """Compile the model with Adam optimizer and categorical crossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def get_model_summary():
    """Print and return model summary."""
    model = build_traffic_density_cnn()
    model = compile_model(model)
    model.summary()
    return model


if __name__ == "__main__":
    print("=" * 60)
    print("  Traffic Density CNN  Architecture")
    print("=" * 60)
    get_model_summary()
