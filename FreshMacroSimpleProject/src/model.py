"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - model.py
Date: INSERT_DATE

Purpose:
Trains, evaluates, saves, loads, and uses the image classifier.
*******************************
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import ProjectConfig
from src.image_features import SimpleImageFeatures


class MacroClassifier:
    """
    A simple Random Forest image classifier.

    This is intentionally easier to explain than a deep learning model.
    """

    def __init__(self) -> None:
        self.feature_tool = SimpleImageFeatures()
        self.model = RandomForestClassifier(
            n_estimators=200,
            random_state=ProjectConfig.RANDOM_SEED,
            class_weight="balanced",
        )

    def prepare_arrays(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert dataframe rows into feature and label arrays.
        """
        x_values = []
        y_values = []

        for _, row in table.iterrows():
            try:
                x_values.append(self.feature_tool.transform(row["file_path"]))
                y_values.append(row["label"])
            except ValueError:
                continue

        if not x_values:
            raise ValueError("No readable images were available for modelling.")

        return np.array(x_values), np.array(y_values)

    def train(self, table: pd.DataFrame) -> dict[str, object]:
        """
        Train the model and save the evaluation outputs.
        """
        ProjectConfig.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        ProjectConfig.REPORT_DIR.mkdir(parents=True, exist_ok=True)

        x, y = self.prepare_arrays(table)

        labels, counts = np.unique(y, return_counts=True)
        use_stratify = len(labels) > 1 and counts.min() >= 2

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.25,
            random_state=ProjectConfig.RANDOM_SEED,
            stratify=y if use_stratify else None,
        )

        self.model.fit(x_train, y_train)
        predictions = self.model.predict(x_test)
        accuracy = float((predictions == y_test).mean())

        report = classification_report(y_test, predictions, zero_division=0)
        report_path = ProjectConfig.REPORT_DIR / "classification_report.txt"
        report_path.write_text(report, encoding="utf-8")

        matrix = confusion_matrix(y_test, predictions, labels=self.model.classes_)
        matrix_path = ProjectConfig.REPORT_DIR / "confusion_matrix.png"

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=self.model.classes_,
        )
        display.plot(xticks_rotation=90)
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(matrix_path)
        plt.close()

        joblib.dump(self.model, ProjectConfig.MODEL_FILE)

        return {
            "accuracy": accuracy,
            "model_path": ProjectConfig.MODEL_FILE,
            "report_path": report_path,
            "matrix_path": matrix_path,
        }

    def load(self) -> None:
        """
        Load the saved model from the outputs/models folder.
        """
        if not ProjectConfig.MODEL_FILE.exists():
            raise FileNotFoundError("Model not found. Train the classifier first.")

        self.model = joblib.load(ProjectConfig.MODEL_FILE)

    def predict_one(self, image_path: str | Path) -> dict[str, object]:
        """
        Predict the class of one image.
        """
        self.load()

        features = self.feature_tool.transform(image_path).reshape(1, -1)
        predicted_class = self.model.predict(features)[0]

        confidence = None
        if hasattr(self.model, "predict_proba"):
            confidence = float(self.model.predict_proba(features).max())

        return {
            "image_path": str(image_path),
            "predicted_class": predicted_class,
            "confidence": confidence,
        }