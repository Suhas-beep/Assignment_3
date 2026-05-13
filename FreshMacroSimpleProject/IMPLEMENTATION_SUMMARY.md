# Implementation Summary

## Project title

Freshwater Macroinvertebrate Image System

## Project goal

The goal of this project was to build a simple Python application that can organise, analyse, and classify freshwater macroinvertebrate images. The system uses a folder-based dataset where each folder represents one macroinvertebrate class. The application allows the user to view a dataset summary, generate exploratory data analysis outputs, train a classifier, and predict the class of a selected image.

## System design

The system was designed as a menu-driven Python application with separate classes and modules. This structure was used so that each part of the project has a clear responsibility. The application is not written as one long script. Instead, the code is divided into separate files for configuration, dataset handling, EDA, feature extraction, classification, and the menu interface.

This design makes the application easier to understand, test, maintain, and explain during the demonstration.

## Main modules and classes

| Module | Class | Purpose |
|---|---|---|
| `config.py` | `ProjectConfig` | Stores the main project paths, output folders, image size, random seed, and supported image file types. |
| `image_library.py` | `ImageLibrary` | Scans the `data/raw` folder, reads image information, and creates a table containing file paths, labels, widths, heights, and file types. |
| `eda_report.py` | `EDAReport` | Generates exploratory data analysis outputs, including class count chart, image size chart, sample image grid, and class summary table. |
| `image_features.py` | `SimpleImageFeatures` | Converts each image into numerical features that can be used by the classifier. |
| `model.py` | `MacroClassifier` | Trains the Random Forest classifier, saves the trained model, creates the classification report, creates the confusion matrix, and predicts new images. |
| `app.py` | `MacroMenuApp` | Provides the menu-driven application that connects all project stages. |
| `run.py` | `main()` | Starts the application. |

## Tools and libraries used

The project uses several Python libraries. `Pandas` is used to store image information in a structured dataframe. `OpenCV` is used to read images, resize them, convert them to grayscale, calculate histograms, and detect edges. `NumPy` is used for numerical arrays and feature vectors. `Matplotlib` and `Seaborn` are used to create visual outputs for EDA and model evaluation. `Scikit-learn` is used to train and evaluate the Random Forest classifier. `Joblib` is used to save and reload the trained model.

## Key features implemented

The application includes the following features:

- dataset indexing from class folders
- dataset summary showing total images, total classes, average width, average height, and class counts
- class count chart
- image size chart
- sample image grid
- class summary table
- image feature extraction
- Random Forest classifier training
- classification report
- confusion matrix
- saved trained model
- single-image prediction
- menu-driven console deployment

## Dataset used for testing

For the working demonstration, three macroinvertebrate classes were used:

- `Leuctra sp`
- `Limnius sp`
- `Leptophlebiidae sp`

The dataset contained 42 images in total. The image distribution was:

- `Leuctra sp`: 19 images
- `Limnius sp`: 14 images
- `Leptophlebiidae sp`: 9 images

The average image width was 600 pixels and the average image height was 362 pixels.

## EDA explanation

The EDA stage was used to understand the dataset before training the classifier. The class count chart shows how many images are available in each class. This is useful because class imbalance can affect classifier performance. The image size chart shows the original image dimensions and confirms whether the images have consistent sizes. The sample image grid provides a quick visual check of the dataset and helps confirm that the images loaded correctly.

The EDA outputs were saved in the `outputs/eda` folder.

## Feature extraction explanation

Instead of using a complex deep learning model, the system uses simple handcrafted image features. Each image is resized to 64 by 64 pixels. The program then extracts:

- mean colour values
- colour variation values
- brightness histogram
- edge density
- aspect ratio

These features were chosen because they are simple, explainable, and suitable for a small software demonstration project.

## Classification explanation

The classifier used in this project is a Random Forest classifier from `scikit-learn`. Random Forest was selected because it can classify numerical feature vectors and is easier to explain than a neural network. The dataset is split into training and testing sets. The model is trained on the training set and evaluated on the test split.

The program saves:

- the trained model in `outputs/models`
- the classification report in `outputs/reports`
- the confusion matrix in `outputs/reports`

In the current test run, the model produced 100% test split accuracy. However, this result should be interpreted cautiously because the demonstration dataset was small, with only 42 images across three classes. A larger dataset with more classes would provide a stronger and more reliable evaluation.

## Deployment explanation

The deployment stage is implemented as a menu-driven console application. The user can choose from six options:

1. show dataset summary
2. create EDA files
3. train classifier
4. predict one image
5. show output folder locations
6. exit

This gives the program a complete application flow instead of only being a set of separate scripts.

## Testing summary

The system was manually tested by running each menu option. The dataset summary option successfully detected 42 images across 3 classes. The EDA option successfully generated charts and a summary table. The training option successfully created the saved model, classification report, and confusion matrix. The prediction option successfully predicted a selected image as `Leuctra sp` with 97.50% confidence. The output folder option successfully displayed the project folder locations.

## Reused or adapted code acknowledgement

This project was developed for the assignment using standard Python library documentation and unit learning concepts. Any code adapted from weekly tutorial material should be acknowledged here before final submission.

## Work division summary

This project was completed individually.

- Member 1: Completed all coding, testing, output verification, and documentation tasks.