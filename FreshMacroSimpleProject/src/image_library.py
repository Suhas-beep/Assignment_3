"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - image_library.py
Date: INSERT_DATE

Purpose:
Reads the dataset folder and creates a table of image information.
*******************************
"""

from pathlib import Path

import cv2
import pandas as pd

from src.config import ProjectConfig


class ImageLibrary:
    """
    Creates a structured index of all images in data/raw.

    The folder name is used as the label.
    For example:
    data/raw/Baetidae/photo1.jpg becomes label = Baetidae.
    """

    def __init__(self, root_folder: Path = ProjectConfig.RAW_DIR) -> None:
        self.root_folder = root_folder

    def build_table(self) -> pd.DataFrame:
        """Return a dataframe containing image paths, labels, and sizes."""
        if not self.root_folder.exists():
            raise FileNotFoundError(f"Folder not found: {self.root_folder}")

        records = []

        for image_path in sorted(self.root_folder.rglob("*")):
            if image_path.suffix.lower() not in ProjectConfig.SUPPORTED_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            height, width = image.shape[:2]

            records.append(
                {
                    "file_path": str(image_path),
                    "label": image_path.parent.name,
                    "width": width,
                    "height": height,
                    "file_type": image_path.suffix.lower(),
                }
            )

        table = pd.DataFrame(records)

        if table.empty:
            raise ValueError(
                "No valid images were found. Put image class folders inside data/raw."
            )

        return table

    def save_table(self) -> Path:
        """Save the image table to outputs/reports."""
        ProjectConfig.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        table = self.build_table()
        table.to_csv(ProjectConfig.INDEX_FILE, index=False)
        return ProjectConfig.INDEX_FILE

    def describe(self) -> str:
        """Return a readable dataset summary."""
        table = self.build_table()
        counts = table["label"].value_counts()

        lines = [
            "Dataset Summary",
            "---------------",
            f"Total images: {len(table)}",
            f"Total classes: {table['label'].nunique()}",
            f"Average image width: {table['width'].mean():.1f} pixels",
            f"Average image height: {table['height'].mean():.1f} pixels",
            "",
            "Images per class:",
        ]

        for label, count in counts.items():
            lines.append(f"- {label}: {count}")

        return "\n".join(lines)