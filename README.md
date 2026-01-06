# AdaBoost Demonstration Project

## Overview
This project demonstrates the use of Adaptive Boosting (AdaBoost) on the Titanic dataset from Kaggle. The goal is to predict whether a passenger survived the Titanic disaster based on various features.

## Prerequisites
- Python 3.x
- Required Python libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## Installation
1. Clone this repository or download the project files.
2. Install the required libraries using pip:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

## Dataset
The Titanic dataset is used for this demonstration. You can download it from Kaggle:
- [Titanic Dataset on Kaggle](https://www.kaggle.com/c/titanic/data)

After downloading the dataset, place the `titanic.csv` file in the `data` directory within the project folder.

## Running the Project
1. Navigate to the project directory:
   ```bash
   cd project
   ```
2. Run the Python script:
   ```bash
   python adaboost_demonstration.py
   ```

## Project Structure
- `adaboost_demonstration.py`: Main script for training and evaluating the AdaBoost model.
- `data/titanic.csv`: Titanic dataset (download from Kaggle).
- `README.md`: This file.

## Output
The script will output the following evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Additionally, it will generate two plots:
1. Feature Importance: A bar plot showing the importance of each feature in the model.
2. Confusion Matrix: A heatmap showing the performance of the model on the test set.

## Notes
- Ensure that the dataset is placed in the correct directory (`data/titanic.csv`).
- The script handles missing values and encodes categorical variables automatically.
- You can adjust the hyperparameters of the AdaBoost classifier in the script to experiment with different configurations.