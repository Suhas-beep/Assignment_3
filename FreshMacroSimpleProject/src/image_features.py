"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - image_features.py
Date: INSERT_DATE

Purpose:
Converts each image into simple numerical features for classification.
*******************************
"""

from pathlib import Path

import cv2
import numpy as np

from src.config import ProjectConfig


class SimpleImageFeatures:
    """
    Extracts simple and explainable image features.

    Features used:
    1. mean colour values
    2. colour variation values
    3. brightness histogram
    4. edge density
    5. aspect ratio
    """

    def __init__(self, image_size: tuple[int, int] = ProjectConfig.IMAGE_SIZE) -> None:
        self.image_size = image_size

    def transform(self, image_path: str | Path) -> np.ndarray:
        """Read one image and return a numerical feature vector."""
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        original_height, original_width = image.shape[:2]
        resized = cv2.resize(image, self.image_size)

        mean_colour = resized.mean(axis=(0, 1))
        colour_spread = resized.std(axis=(0, 1))

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
        histogram = histogram / (histogram.sum() + 0.000001)

        edges = cv2.Canny(gray, 80, 160)
        edge_density = np.array([edges.mean() / 255.0])

        aspect_ratio = np.array([original_width / max(original_height, 1)])

        features = np.concatenate(
            [mean_colour, colour_spread, histogram, edge_density, aspect_ratio]
        )

        return features.astype("float32")