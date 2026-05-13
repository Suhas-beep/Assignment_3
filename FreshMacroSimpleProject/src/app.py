"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - app.py
Date: INSERT_DATE

Purpose:
Provides the menu-driven deployed application.
*******************************
"""

from pathlib import Path

from src.config import ProjectConfig
from src.eda_report import EDAReport
from src.image_library import ImageLibrary
from src.model import MacroClassifier


class MacroMenuApp:
    """
    A simple console application that connects all project stages.
    """

    def __init__(self) -> None:
        ProjectConfig.make_folders()
        self.library = ImageLibrary()
        self.classifier = MacroClassifier()

    def run(self) -> None:
        """Run the application menu."""
        while True:
            print("\nFreshwater Macroinvertebrate Image System")
            print("1. Show dataset summary")
            print("2. Create EDA files")
            print("3. Train classifier")
            print("4. Predict one image")
            print("5. Show output folder locations")
            print("6. Exit")

            choice = input("Choose an option: ").strip()

            if choice == "1":
                self.show_summary()
            elif choice == "2":
                self.create_eda()
            elif choice == "3":
                self.train_classifier()
            elif choice == "4":
                self.predict_image()
            elif choice == "5":
                self.show_locations()
            elif choice == "6":
                print("Program closed.")
                break
            else:
                print("Invalid option. Please choose a number from 1 to 6.")

    def show_summary(self) -> None:
        """Show dataset summary and save the image index."""
        try:
            print()
            print(self.library.describe())
            index_file = self.library.save_table()
            print(f"\nImage index saved to: {index_file}")
        except Exception as error:
            print(f"Summary error: {error}")

    def create_eda(self) -> None:
        """Create EDA charts and tables."""
        try:
            table = self.library.build_table()
            report = EDAReport(table)
            output_files = report.make_all()
            self.library.save_table()

            print("\nEDA files created:")
            for file in output_files:
                print(f"- {file}")
        except Exception as error:
            print(f"EDA error: {error}")

    def train_classifier(self) -> None:
        """Train and save the classifier."""
        try:
            table = self.library.build_table()
            result = self.classifier.train(table)

            print("\nTraining complete.")
            print(f"Test split accuracy: {result['accuracy']:.2%}")
            print(f"Model saved to: {result['model_path']}")
            print(f"Classification report saved to: {result['report_path']}")
            print(f"Confusion matrix saved to: {result['matrix_path']}")
        except Exception as error:
            print(f"Training error: {error}")

    def predict_image(self) -> None:
        """Predict one image selected by path."""
        try:
            image_path = input("Paste image path here: ").strip().strip('"')

            if not image_path:
                print("No image path entered.")
                return

            result = self.classifier.predict_one(Path(image_path))

            print("\nPrediction result")
            print("-----------------")
            print(f"Image: {result['image_path']}")
            print(f"Predicted class: {result['predicted_class']}")

            if result["confidence"] is not None:
                print(f"Confidence: {result['confidence']:.2%}")
        except Exception as error:
            print(f"Prediction error: {error}")

    def show_locations(self) -> None:
        """Print important project folder paths."""
        print("\nProject folder locations")
        print("------------------------")
        print(f"Raw dataset folder: {ProjectConfig.RAW_DIR}")
        print(f"Test images folder: {ProjectConfig.TEST_DIR}")
        print(f"EDA outputs: {ProjectConfig.EDA_DIR}")
        print(f"Model outputs: {ProjectConfig.MODEL_DIR}")
        print(f"Report outputs: {ProjectConfig.REPORT_DIR}")
