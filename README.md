RAIN PREDICTION APP LINK ------ https://modeltask-r2t9voquwe29pwcxrtatwp.streamlit.app/


# Weather Prediction ML Project

This project predicts whether it will rain tomorrow using various machine learning models on Australian weather data.

## Files

- `CODE.ipynb`: Main notebook for model training, evaluation, and hyperparameter tuning.
- `PREPROCESS.ipynb`: Data cleaning and preprocessing steps.
- `visuals.ipynb`: Data visualization and exploratory analysis.
- `cleaned_dataset.csv`: Preprocessed weather dataset.
- `random_3000_rows.csv`: Random sample of 3000 rows from the dataset.
- `weatherAUS.csv`: Original raw weather data.

## Usage

1. **Preprocessing**  
   Run `PREPROCESS.ipynb` to clean and prepare the data.

2. **Model Training**  
   Use `CODE.ipynb` to train and evaluate models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, etc.).

3. **Visualization**  
   Explore data distributions and class balance in `visuals.ipynb`.

## Requirements

- Python 3.7+
- pandas
- scikit-learn
- imbalanced-learn
- matplotlib
- seaborn
- numpy

Install dependencies:
```sh
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn numpy
```

## Project Structure

- Data preprocessing and sampling
- Model training and comparison
- Hyperparameter tuning (GridSearchCV)
- Evaluation metrics: Accuracy, Precision, Recall, F1 Score, ROC Curve, Confusion Matrix
