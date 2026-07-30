# Network Intrusion Detection — ML Classifier Comparison

## Research Question

Which machine learning models minimise dangerous misclassifications in network intrusion detection, and is a simpler model safer to deploy than a complex one?

## Dataset

CICIDS 2017 — Canadian Institute for Cybersecurity
2.8 million real network traffic records, 78 features, binary classification (Benign vs Attack)

## Models Evaluated

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost (default + hyperparameter tuned)

## Key Finding

XGBoost (tuned) achieved the lowest false negative rate of 0.08%, missing only 94 attacks out of 111,772. Logistic Regression missed 17,353 — a 99.5% difference.

## Project Structure

```
network-intrusion-detection/
├── notebooks/
│   └── exp.py                          # Full ML pipeline: preprocessing, training, evaluation
├── outputs/
│   ├── *.pkl                           # Saved trained models (logistic regression, decision tree, random forest, XGBoost)
│   └── *.png                           # Charts: accuracy comparison, false negative rate, ROC curves, feature importance
└── network_intrusion_detection_paper.docx   # Full research paper
```

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- joblib

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib joblib
```

## How to Run

1. Download the CICIDS 2017 dataset from https://www.unb.ca/cic/datasets/ids-2017.html
2. Place the CSV files in a `data/` folder in the project root
3. Run the pipeline:

```bash
python notebooks/exp.py
```

This will train and evaluate all four models, save the trained models to `outputs/`, and generate the comparison charts.

## Author

Sonu Ravish | MSc AI Portfolio Project | London, 2026