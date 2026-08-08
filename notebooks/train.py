import pandas as pd
import os

data_path = '../data/'
files = os.listdir(data_path)
print(files)
import pandas as pd
import os

data_path = '../data/'
dfs = []

for file in os.listdir(data_path):
    if file.endswith('.csv'):
        df = pd.read_csv(data_path + file, low_memory=False)
        dfs.append(df)

data = pd.concat(dfs, ignore_index=True)

print("Shape:", data.shape)
print("Columns:", data.columns.tolist())
print(data[' Label'].value_counts())
print(data.isnull().sum().sum())
print(data.shape)
data = data.dropna()
print(data.shape)
import numpy as np
print((data == np.inf).sum().sum())
print((data == -np.inf).sum().sum())
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()
print(data.shape)
data[' Label'] = data[' Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
print(data[' Label'].value_counts())
X = data.drop(' Label', axis=1)
y = data[' Label']
print(X.shape)
print(y.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
from sklearn.metrics import classification_report, confusion_matrix

y_pred = lr.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
print(confusion_matrix(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
from xgboost import XGBClassifier

xgb = XGBClassifier(random_state=42, eval_metric='logloss')
xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))
import matplotlib.pyplot as plt

models = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
missed_attacks = [17353, 324, 206, 113]

plt.figure(figsize=(10, 6))
plt.bar(models, missed_attacks, color=['red', 'orange', 'blue', 'green'])
plt.title('Missed Attacks (False Negatives) by Model')
plt.xlabel('Model')
plt.ylabel('Number of Missed Attacks')
plt.tight_layout()
plt.savefig('../outputs/missed_attacks.png')
plt.show()
models = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
accuracy = [0.94, 0.9994, 0.9996, 0.9997]

plt.figure(figsize=(10, 6))
plt.bar(models, accuracy, color=['red', 'orange', 'blue', 'green'])
plt.title('Accuracy Comparison by Model')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.ylim(0.90, 1.0)
plt.tight_layout()
plt.savefig('../outputs/accuracy_comparison.png')
plt.show()
models = ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']
false_negative_rate = [17353/111772, 324/111772, 206/111772, 113/111772]

plt.figure(figsize=(10, 6))
plt.bar(models, false_negative_rate, color=['red', 'orange', 'blue', 'green'])
plt.title('False Negative Rate by Model')
plt.xlabel('Model')
plt.ylabel('False Negative Rate')
plt.tight_layout()
plt.savefig('../outputs/false_negative_rate.png')
plt.show()
import joblib

joblib.dump(lr, '../outputs/logistic_regression.pkl')
joblib.dump(dt, '../outputs/decision_tree.pkl')
joblib.dump(rf, '../outputs/random_forest.pkl')
joblib.dump(xgb, '../outputs/xgboost.pkl')

print("Models saved successfully")