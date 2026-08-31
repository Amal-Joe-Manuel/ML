import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = load_breast_cancer()
X = data.data
y = data.target
print("Dataset Shape:", X.shape)
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(np.unique(y)))
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
mle_model = LogisticRegression(
    C=1e9,
    solver="lbfgs",
    max_iter=1000
)
mle_model.fit(X_train, y_train)

l1_model = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    C=1.0,
    max_iter=1000
)
l1_model.fit(X_train, y_train)

l2_model = LogisticRegression(
    penalty="l2",
    solver="lbfgs",
    C=1.0,
    max_iter=1000
)
l2_model.fit(X_train, y_train)

mle_pred = mle_model.predict(X_test)
l1_pred = l1_model.predict(X_test)
l2_pred = l2_model.predict(X_test)
mle_accuracy = accuracy_score(y_test, mle_pred)
l1_accuracy = accuracy_score(y_test, l1_pred)
l2_accuracy = accuracy_score(y_test, l2_pred)

print("\n========== Accuracy Comparison ==========")
print("MLE (No Regularization) :", round(mle_accuracy, 4))
print("MAP (L1 Regularization) :", round(l1_accuracy, 4))
print("MAP (L2 Regularization) :", round(l2_accuracy, 4))

coefficient_summary = pd.DataFrame({
    "Feature": data.feature_names[:5],
    "MLE": mle_model.coef_[0][:5],
    "L1 (MAP)": l1_model.coef_[0][:5],
    "L2 (MAP)": l2_model.coef_[0][:5]
})
coefficient_summary = coefficient_summary.round(4)
print("\n========== Coefficient Summary ==========")
print(coefficient_summary.to_string(index=False))
print("\n========== Observation ==========")
print("1. MLE estimates parameters without regularization.")
print("2. L1 regularization (MAP) performs feature selection by making some coefficients zero.")
print("3. L2 regularization (MAP) shrinks coefficient values while retaining all features.")
print("4. Regularization helps reduce overfitting and improves generalization.")
print("\nProgram Executed Successfully.")