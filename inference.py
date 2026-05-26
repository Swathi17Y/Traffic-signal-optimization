"""
CNN Inference Module
====================
Provides real-time traffic density classification for the simulation loop.
Generates single-road images from TraCI vehicle data and classifies them.
"""

import os
import numpy as np
import tensorflow as tf
from PIL import Image

from cnn_model import CLASS_NAMES, IMG_SIZE
from renderer import render_road

# Paths
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_density_cnn.h5")

# Density class representative vehicle count mapping
DENSITY_TO_COUNT = {
    "empty": 1,
    "low": 5,
    "medium": 12,
    "high": 20,
    "congested": 33,
}


class TrafficDensityClassifier:
    """
    CNN-based traffic density classifier.
    Loads the trained model and provides inference methods.
    """

    def __init__(self, model_path=MODEL_PATH):
        """Load the trained CNN model."""
        print(f" Loading CNN model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        self.model.summary()
        print(" CNN model loaded successfully\n")

        # Track inference accuracy
        self.total_predictions = 0
        self.correct_predictions = 0

    def predict_from_image(self, image):
        """
        Predict traffic density from a PIL Image.
        """
        # Preprocess
        img_resized = image.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img_resized, dtype=np.float32) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = self.model.predict(img_batch, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        class_name = CLASS_NAMES[class_idx]
        vehicle_estimate = DENSITY_TO_COUNT[class_name]

        return class_name, confidence, vehicle_estimate

    def predict_edge_density(self, edge_id, vehicle_data, edge_len):
        """
        Predict traffic density for a specific SUMO edge.

        Args:
            edge_id: edge ID (e.g. "E0", "E4")
            vehicle_data: list of tuples (pos, lane) for all vehicles on this edge
            edge_len: length of this edge in meters

        Returns:
            dict with prediction details:
                - 'predicted_class': class_name
                - 'confidence': confidence
                - 'estimated_count': estimated count
        """
        # Map vehicles to the horizontal road template
        visible_len = 60.0
        rendered_vehicles = []
        for pos, lane in vehicle_data:
            if pos > edge_len - visible_len:
                offset = pos - (edge_len - visible_len)
                x = 2.0 + (offset / visible_len) * 53.0
                rendered_vehicles.append({
                    'x': x,
                    'lane': lane
                })

        # Render image
        image = render_road(rendered_vehicles)

        # Predict
        class_name, confidence, estimated_count = self.predict_from_image(image)

        # Determine actual density class for accuracy tracking (based on visible range)
        actual_count = len(rendered_vehicles)
        actual_class = self._count_to_class(actual_count)

        self.total_predictions += 1
        if class_name == actual_class:
            self.correct_predictions += 1

        running_accuracy = (
            self.correct_predictions / self.total_predictions * 100
            if self.total_predictions > 0 else 0.0
        )

        return {
            'predicted_class': class_name,
            'actual_class': actual_class,
            'confidence': confidence,
            'estimated_count': estimated_count,
            'actual_count': actual_count,
            'correct': class_name == actual_class,
            'running_accuracy': running_accuracy,
        }

    def predict_from_vehicle_count(self, actual_count, vehicle_positions=None):
        """
        Generate a synthetic image based on vehicle count and predict density.
        Provided for backwards compatibility.
        """
        if vehicle_positions is None:
            # Generate synthetic vehicles
            from generate_dataset import generate_random_vehicles
            vehicles = generate_random_vehicles(actual_count)
            image = render_road(vehicles)
        else:
            # Map vehicle_positions (which might be (pos, direction) or (x, y))
            vehicles = []
            for i, p_data in enumerate(vehicle_positions):
                if isinstance(p_data, (list, tuple)) and len(p_data) == 2:
                    val1, val2 = p_data
                    if isinstance(val2, str):  # (pos, direction)
                        pos, direction = val1, val2
                        edge_len = 117.31 if direction == "horizontal" else 54.16
                        visible_len = 60.0
                        if pos > edge_len - visible_len:
                            offset = pos - (edge_len - visible_len)
                            x = 2.0 + (offset / visible_len) * 53.0
                            vehicles.append({'x': x, 'lane': i % 3})
                    else:  # (x, y)
                        vx, vy = val1, val2
                        x = 2.0 + (vx / 280.0) * 51.0
                        vehicles.append({'x': x, 'lane': i % 3})
            image = render_road(vehicles)

        class_name, confidence, estimated_count = self.predict_from_image(image)
        actual_class = self._count_to_class(actual_count)

        self.total_predictions += 1
        if class_name == actual_class:
            self.correct_predictions += 1

        running_accuracy = (
            self.correct_predictions / self.total_predictions * 100
            if self.total_predictions > 0 else 0.0
        )

        return {
            'predicted_class': class_name,
            'actual_class': actual_class,
            'confidence': confidence,
            'estimated_count': estimated_count,
            'actual_count': actual_count,
            'correct': class_name == actual_class,
            'running_accuracy': running_accuracy,
        }

    def _count_to_class(self, count):
        """Map a vehicle count to a density class."""
        if count <= 2:
            return "empty"
        elif count <= 7:
            return "low"
        elif count <= 15:
            return "medium"
        elif count <= 25:
            return "high"
        else:
            return "congested"

    def get_accuracy_stats(self):
        """Get cumulative accuracy statistics."""
        return {
            'total_predictions': self.total_predictions,
            'correct_predictions': self.correct_predictions,
            'accuracy': (
                self.correct_predictions / self.total_predictions * 100
                if self.total_predictions > 0 else 0.0
            ),
        }


if __name__ == "__main__":
    print("=" * 60)
    print("  CNN Inference Module  Test Run")
    print("=" * 60)

    classifier = TrafficDensityClassifier()

    # Test with various vehicle counts
    test_counts = [0, 3, 10, 20, 35]
    for count in test_counts:
        result = classifier.predict_from_vehicle_count(count)
        status = "✅" if result['correct'] else "❌"
        print(f"  {status} Count={count:2d}  "
              f"Actual={result['actual_class']:10s} "
              f"Predicted={result['predicted_class']:10s} "
              f"Conf={result['confidence']:.2f}")

    stats = classifier.get_accuracy_stats()
    print(f"\n   Running accuracy: {stats['accuracy']:.1f}% "
          f"({stats['correct_predictions']}/{stats['total_predictions']})")
