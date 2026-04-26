import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
import joblib

RANDOM_STATE = 42
ALERT_THRESHOLD = 0.05

print("Загрузка датасета")

dataset = fetch_ucirepo(id=601)
X_raw = dataset.data.features
y_raw = dataset.data.targets
y = y_raw["Machine failure"]

print(f"Размер датасета: {X_raw.shape}")
print(f"Типы признаков:\n{X_raw.dtypes}")
print(f"Пропуски:\n{X_raw.isnull().sum()}")
print(f"Распределение целевой переменной:\n{y.value_counts()}")



X = pd.get_dummies(X_raw, columns=["Type"], drop_first=False)

numeric_cols = [c for c in X.columns if X[c].dtype in [np.float64, np.int64]]
scaler = StandardScaler()

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_val_scaled[numeric_cols] = scaler.transform(X_val[numeric_cols])

print(f"Train: {X_train.shape[0]}")
print(f"Validation: {X_val.shape[0]}")

lr = LogisticRegression(
    random_state=RANDOM_STATE, max_iter=1000, class_weight="balanced"
)

lr.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(
    n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced"
)
rf.fit(X_train, y_train)


def print_metrics(name, model, X_val_input, y_val):
    proba = model.predict_proba(X_val_input)[:, 1]
    pred = model.predict(X_val_input)

    print(f"\n--- {name} ---")
    print(f"ROC-AUC:   {roc_auc_score(y_val, proba):.4f}")
    print(f"Precision: {precision_score(y_val, pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_val, pred, zero_division=0):.4f}")
    print(f"F1:        {f1_score(y_val, pred, zero_division=0):.4f}")
    print(classification_report(y_val, pred, zero_division=0))


print_metrics("Logistic Regression", lr, X_val_scaled, y_val)
print_metrics("Random Forest", rf, X_val, y_val)

print("Основная метрика ROC-AUC, из-за того, что датасет несбалансирован")
proba_rf = rf.predict_proba(X_val)[:, 1]
results = pd.DataFrame({
    "sample_id": X_val.index,
    "actual": y_val.values,
    "probability": proba_rf.round(4),
    "alert": proba_rf >= ALERT_THRESHOLD,
})
print(results.to_string(index=False))
print(f"\nВсего алертов: {results['alert'].sum()}")
print(f"Реальных отказов в validation: {y_val.sum()}")

joblib.dump(rf, "model.pkl")
