"""
Synthetic Traffic Image Dataset Generator (Single-Road Template)
================================================================
Generates horizontal approach road images with varying vehicle densities.
Uses the shared renderer.py to ensure 100% training-inference match.
Supports both free-flowing and queued vehicle spatial distributions.

Classes:
  - empty     : 0-2 vehicles
  - low       : 3-7 vehicles
  - medium    : 8-15 vehicles
  - high      : 16-25 vehicles
  - congested : 26-40 vehicles
"""

import os
import random
import numpy as np
from PIL import Image

from renderer import render_road, VEHICLE_COLORS, IMG_SIZE

# Configuration
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")

CLASSES = {
    "empty":     (0, 2),
    "low":       (3, 7),
    "medium":    (8, 15),
    "high":      (16, 25),
    "congested": (26, 40),
}

TRAIN_PER_CLASS = 800
VAL_PER_CLASS = 100
TEST_PER_CLASS = 100


def generate_random_vehicles(num_vehicles):
    """
    Generate non-overlapping vehicles on a single 3-lane road template.
    Supports both free-flowing (random) and queued (clustered near stop line) distributions.
    """
    vehicles = []
    
    # 50% chance to generate a queue (clustered at the stop line on the right)
    is_queued = random.random() < 0.5
    
    if is_queued and num_vehicles > 0:
        # Define x slots from right to left: 53 down to 2 with spacing of ~6.5px (about 12 meters in SUMO)
        # We add some jitter to make it look organic
        slots_x = [53 - i * 6.5 for i in range(15)]
        
        # Keep track of filled slots per lane (0, 1, 2)
        lane_indices = [0, 1, 2]
        lane_next_slot = {0: 0, 1: 0, 2: 0}
        
        for _ in range(num_vehicles):
            # Pick a lane with the smallest next slot index (to fill evenly from right)
            available_lanes = [l for l in lane_indices if lane_next_slot[l] < len(slots_x)]
            if not available_lanes:
                break
                
            # Pick one of the available lanes
            lane = random.choice(available_lanes)
            slot_idx = lane_next_slot[lane]
            
            # Place vehicle with some jitter
            x_base = slots_x[slot_idx]
            x = x_base + random.uniform(-1.5, 1.5)
            x = np.clip(x, 2, 53)
            
            vehicles.append({
                'x': x,
                'lane': lane,
                'color': random.choice(VEHICLE_COLORS)
            })
            
            lane_next_slot[lane] += 1
            
    else:
        # Free-flowing random placement
        placed = 0
        max_attempts = 1500
        attempts = 0
        while placed < num_vehicles and attempts < max_attempts:
            attempts += 1
            if num_vehicles > 25:
                min_dist = 3.5
            elif num_vehicles > 15:
                min_dist = 5.0
            else:
                min_dist = 8.0
                
            lane = random.randint(0, 2)
            x = random.uniform(2, 53)
            
            # Check overlap on the same lane
            overlap = False
            for v in vehicles:
                if v['lane'] == lane and abs(v['x'] - x) < min_dist:
                    overlap = True
                    break
                    
            if not overlap:
                vehicles.append({
                    'x': x,
                    'lane': lane,
                    'color': random.choice(VEHICLE_COLORS)
                })
                placed += 1
                
        # Force-place remaining if needed
        if placed < num_vehicles:
            attempts = 0
            while placed < num_vehicles and attempts < 1000:
                attempts += 1
                lane = random.randint(0, 2)
                x = random.uniform(2, 53)
                overlap = False
                for v in vehicles:
                    if v['lane'] == lane and abs(v['x'] - x) < 3.0:  # Physical limit
                        overlap = True
                        break
                if not overlap:
                    vehicles.append({
                        'x': x,
                        'lane': lane,
                        'color': random.choice(VEHICLE_COLORS)
                    })
                    placed += 1
                    
    return vehicles


def generate_dataset():
    print("=" * 60)
    print("  Unified Traffic Dataset Generator (Single-Road Template)")
    print("=" * 60)

    # Split configuration: train, val, test
    splits = [("train", TRAIN_PER_CLASS), ("val", VAL_PER_CLASS), ("test", TEST_PER_CLASS)]

    for split, count_per_class in splits:
        print(f"\n[*] Generating {split} set ({count_per_class} images per class)...")

        for class_name, (min_v, max_v) in CLASSES.items():
            class_dir = os.path.join(DATASET_DIR, split, class_name)
            os.makedirs(class_dir, exist_ok=True)

            for i in range(count_per_class):
                num_vehicles = random.randint(min_v, max_v)
                vehicles = generate_random_vehicles(num_vehicles)
                img = render_road(vehicles)
                img.save(os.path.join(class_dir, f"{class_name}_{i:04d}.png"))

            print(f"   [OK] {class_name:12s} -> {count_per_class} images ({min_v}-{max_v} vehicles)")

    total = sum(s[1] for s in splits) * len(CLASSES)
    print(f"\n[DONE] Dataset generation complete!")
    print(f"   Total images: {total}")
    print(f"   Location:     {os.path.abspath(DATASET_DIR)}")


if __name__ == "__main__":
    generate_dataset()
