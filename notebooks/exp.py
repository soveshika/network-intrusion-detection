from xgboost import XGBClassifier
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# Load data
data_path = '../data/'
dfs = []
for file in os.listdir(data_path):
    if file.endswith('.csv'):
        df = pd.read_csv(data_path + file, low_memory=False)
        dfs.append(df)
data = pd.concat(dfs, ignore_index=True)

# Clean data
data = data.dropna()
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()

# Binary labels
data[' Label'] = data[' Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

# Split X and y
X = data.drop(' Label', axis=1)
y = data[' Label']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Load saved models
lr = joblib.load('../outputs/logistic_regression.pkl')
dt = joblib.load('../outputs/decision_tree.pkl')
rf = joblib.load('../outputs/random_forest.pkl')
xgb = joblib.load('../outputs/xgboost.pkl')
print("Models loaded successfully")

# Predictions
y_pred = lr.predict(X_test)
y_pred_dt = dt.predict(X_test)
y_pred_rf = rf.predict(X_test)
y_pred_xgb = xgb.predict(X_test)

# Charts
models = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
missed_attacks = [17353, 324, 206, 113]
plt.figure(figsize=(10, 6))
plt.bar(models, missed_attacks, color=['red', 'orange', 'blue', 'green'])
plt.title('Missed Attacks (False Negatives) by Model')
plt.xlabel('Model')
plt.ylabel('Number of Missed Attacks')
plt.tight_layout()
plt.savefig('../outputs/missed_attacks.png')

accuracy = [0.94, 0.9994, 0.9996, 0.9997]
plt.figure(figsize=(10, 6))
plt.bar(models, accuracy, color=['red', 'orange', 'blue', 'green'])
plt.title('Accuracy Comparison by Model')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.ylim(0.90, 1.0)
plt.tight_layout()
plt.savefig('../outputs/accuracy_comparison.png')

false_negative_rate = [17353/111772, 324/111772, 206/111772, 113/111772]
plt.figure(figsize=(10, 6))
plt.bar(models, false_negative_rate, color=['red', 'orange', 'blue', 'green'])
plt.title('False Negative Rate by Model')
plt.xlabel('Model')
plt.ylabel('False Negative Rate')
plt.tight_layout()
plt.savefig('../outputs/false_negative_rate.png')

print("Done")

feature_names = data.drop(' Label', axis=1).columns
importances = xgb.feature_importances_

feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=False).head(15)

plt.figure(figsize=(10, 8))
plt.barh(feat_df['Feature'], feat_df['Importance'], color='green')
plt.title('Top 15 Important Features - XGBoost')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('../outputs/feature_importance.png')
print("Feature importance chart saved")
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10, 6))

models_list = [('Logistic Regression', lr, 'red'), 
               ('Decision Tree', dt, 'orange'),
               ('Random Forest', rf, 'blue'), 
               ('XGBoost', xgb, 'green')]

for name, model, color in models_list:
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, label=f'{name} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/roc_curves.png')
print("ROC curves saved")
from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'subsample': [0.7, 0.8, 1.0]
}

xgb_tuned = XGBClassifier(random_state=42, eval_metric='logloss')

search = RandomizedSearchCV(xgb_tuned, param_grid, n_iter=10, 
                            cv=3, random_state=42, n_jobs=-1)
search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)

y_pred_tuned = search.best_estimator_.predict(X_test)
print(confusion_matrix(y_test, y_pred_tuned))
print(classification_report(y_test, y_pred_tuned))
joblib.dump(search.best_estimator_, '../outputs/xgboost_tuned.pkl')
print("Tuned model saved")