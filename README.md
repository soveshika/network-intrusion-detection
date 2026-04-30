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
- `notebooks/` — full ML pipeline
- `outputs/` — saved models and charts
- Research paper included in root folder

## How to Run
1. Download CICIDS 2017 dataset from https://www.unb.ca/cic/datasets/ids-2017.html
2. Place CSV files in `data/` folder
3. Run `python notebooks/exp.py`

## Author
Sonu Ravish | MSc AI Portfolio Project | London, 2026