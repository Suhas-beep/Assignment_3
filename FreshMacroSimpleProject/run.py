"""
*******************************
Student ID: INSERT_STUDENT_ID_ONLY
Group: INSERT_GROUP_NUMBER
Assessment 3 - run.py
Date: INSERT_DATE

Purpose:
Starts the menu-driven macroinvertebrate image analysis application.
*******************************
"""

from src.app import MacroMenuApp


def main() -> None:
    """Start the application."""
    app = MacroMenuApp()
    app.run()


if __name__ == "__main__":
    main()
