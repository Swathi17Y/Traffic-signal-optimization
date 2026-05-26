"""
Unified Road Renderer for Traffic Simulation and Training
==========================================================
Renders a 64x64 image of a single approach road with traffic.
Used consistently for both training dataset generation and real-time SUMO inference.
"""

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 64

# Color Palette (Slate dark mode)
COLOR_BG = (15, 23, 42)          # Slate 900 (Background)
COLOR_ROAD = (51, 65, 85)        # Slate 600 (Road surface)
COLOR_DIVIDER = (100, 116, 139)  # Slate 400 (Dashed lane dividers)
COLOR_STOP_LINE = (241, 245, 249) # Slate 50 (Solid stop line)

# Vehicle colors (Vibrant glowing neon colors)
VEHICLE_COLORS = [
    (239, 68, 68),   # Red
    (59, 130, 246),  # Blue
    (16, 185, 129),  # Green
    (245, 158, 11),  # Yellow / Orange
    (236, 72, 153),  # Pink
    (139, 92, 246),  # Purple
    (6, 182, 212),   # Cyan
]


def render_road(vehicles, img_size=IMG_SIZE):
    """
    Renders a single approach road with vehicle shapes.

    Args:
        vehicles: List of dicts, each with:
                  - 'x': position along the road (0 to 55)
                  - 'lane': lane index (0, 1, or 2)
                  - 'color': optional RGB color tuple
        img_size: size of the output image (64x64)

    Returns:
        PIL.Image of the rendered road
    """
    # Create background image
    img = Image.new("RGB", (img_size, img_size), COLOR_BG)
    draw = ImageDraw.Draw(img)

    # Draw horizontal road surface (height of 18 pixels: y from 23 to 40 inclusive)
    draw.rectangle([0, 23, img_size - 1, 40], fill=COLOR_ROAD)

    # Draw dashed lane dividers at y = 29 and y = 35
    for y in [29, 35]:
        x = 0
        while x < img_size:
            draw.line([x, y, min(x + 3, img_size - 1), y], fill=COLOR_DIVIDER, width=1)
            x += 6

    # Draw stop line (solid white vertical line at x = 55)
    draw.rectangle([55, 23, 56, 40], fill=COLOR_STOP_LINE)

    # Draw vehicles
    for i, v in enumerate(vehicles):
        x = v['x']
        lane = v['lane']
        color = v.get('color', VEHICLE_COLORS[i % len(VEHICLE_COLORS)])

        # Map lane index (0, 1, 2) to center-y
        if lane == 0:
            py = 38
        elif lane == 1:
            py = 32
        else:
            py = 26

        # Draw vehicle body (5x3 rectangle centered at px, py)
        px = int(np.clip(x, 2, 53))
        draw.rectangle([px - 2, py - 1, px + 2, py + 1], fill=color)

        # Add details for premium look:
        # Headlights (yellow dots at front/right side)
        draw.point([px + 2, py - 1], fill=(253, 224, 71))
        draw.point([px + 2, py + 1], fill=(253, 224, 71))

        # Taillights (red dots at back/left side)
        draw.point([px - 2, py - 1], fill=(239, 68, 68))
        draw.point([px - 2, py + 1], fill=(239, 68, 68))

    # Add slight Gaussian noise to simulate camera grain
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, 1.5, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)
