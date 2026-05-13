"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - eda_report.py
Date: INSERT_DATE

Purpose:
Creates simple EDA charts and tables for the image dataset.
*******************************
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import ProjectConfig


class EDAReport:
    """
    Generates visual summaries of the dataset before model training.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        ProjectConfig.EDA_DIR.mkdir(parents=True, exist_ok=True)

    def class_count_chart(self) -> Path:
        """Save a chart showing how many images are in each class."""
        output_path = ProjectConfig.EDA_DIR / "class_count_chart.png"

        plt.figure(figsize=(12, 6))
        order = self.table["label"].value_counts().index
        sns.countplot(data=self.table, x="label", order=order)
        plt.title("Image Count per Macroinvertebrate Class")
        plt.xlabel("Class")
        plt.ylabel("Number of Images")
        plt.xticks(rotation=75, ha="right")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

        return output_path

    def image_size_chart(self) -> Path:
        """Save a chart showing the original image width and height."""
        output_path = ProjectConfig.EDA_DIR / "image_size_chart.png"

        plt.figure(figsize=(8, 6))
        sns.scatterplot(
            data=self.table,
            x="width",
            y="height",
            hue="label",
            legend=False,
        )
        plt.title("Original Image Width and Height")
        plt.xlabel("Width in pixels")
        plt.ylabel("Height in pixels")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

        return output_path

    def sample_image_grid(self) -> Path:
        """Save a 3 by 3 grid of sample images."""
        output_path = ProjectConfig.EDA_DIR / "sample_image_grid.png"

        sample = self.table.sample(
            n=min(9, len(self.table)),
            random_state=ProjectConfig.RANDOM_SEED,
        )

        fig, axes = plt.subplots(3, 3, figsize=(9, 9))
        axes = axes.flatten()

        for axis, (_, row) in zip(axes, sample.iterrows()):
            image = cv2.imread(row["file_path"])
            if image is None:
                axis.axis("off")
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            axis.imshow(image)
            axis.set_title(row["label"], fontsize=9)
            axis.axis("off")

        for axis in axes[len(sample):]:
            axis.axis("off")

        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

        return output_path

    def class_summary_table(self) -> Path:
        """Save a CSV file summarising image size by class."""
        output_path = ProjectConfig.EDA_DIR / "class_summary_table.csv"

        summary = (
            self.table.groupby("label")
            .agg(
                image_count=("file_path", "count"),
                mean_width=("width", "mean"),
                mean_height=("height", "mean"),
                smallest_width=("width", "min"),
                largest_width=("width", "max"),
                smallest_height=("height", "min"),
                largest_height=("height", "max"),
            )
            .round(2)
            .reset_index()
        )

        summary.to_csv(output_path, index=False)
        return output_path

    def make_all(self) -> list[Path]:
        """Create all EDA outputs."""
        return [
            self.class_count_chart(),
            self.image_size_chart(),
            self.sample_image_grid(),
            self.class_summary_table(),
        ]