"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - config.py
Date: INSERT_DATE

Purpose:
Stores folder paths and reusable settings.
*******************************
"""

from pathlib import Path


class ProjectConfig:
    """
    Stores project-wide settings in one place.
    """

    BASE_DIR = Path(__file__).resolve().parent.parent

    DATA_DIR = BASE_DIR / "data"
    RAW_DIR = DATA_DIR / "raw"
    TEST_DIR = DATA_DIR / "test"

    OUTPUT_DIR = BASE_DIR / "outputs"
    EDA_DIR = OUTPUT_DIR / "eda"
    MODEL_DIR = OUTPUT_DIR / "models"
    REPORT_DIR = OUTPUT_DIR / "reports"

    INDEX_FILE = REPORT_DIR / "image_index.csv"
    MODEL_FILE = MODEL_DIR / "macro_classifier.joblib"

    IMAGE_SIZE = (64, 64)
    RANDOM_SEED = 42
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    @classmethod
    def make_folders(cls) -> None:
        """Create all required folders."""
        for folder in [
            cls.RAW_DIR,
            cls.TEST_DIR,
            cls.EDA_DIR,
            cls.MODEL_DIR,
            cls.REPORT_DIR,
        ]:
            folder.mkdir(parents=True, exist_ok=True)