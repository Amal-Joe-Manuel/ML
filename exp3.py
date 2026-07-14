import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)
from sklearn.metrics import (
    mean_squared_error,
    r2_score
)
from tabulate import tabulate

diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

linear_model = LinearRegression()
linear_model.fit(
    X_train,
    y_train
)
linear_prediction = linear_model.predict(
    X_test
)

ridge = Ridge()
ridge_parameters = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}
ridge_cv = GridSearchCV(
    ridge,
    ridge_parameters,
    cv=5
)
ridge_cv.fit(
    X_train,
    y_train
)
ridge_prediction = ridge_cv.predict(
    X_test
)

lasso = Lasso(
    max_iter=10000
)
lasso_parameters = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}
lasso_cv = GridSearchCV(
    lasso,
    lasso_parameters,
    cv=5
)
lasso_cv.fit(
    X_train,
    y_train
)


lasso_prediction = lasso_cv.predict(
    X_test
)


# ------------------------------------------------
# 8. Evaluation Metrics
# ------------------------------------------------

linear_mse = mean_squared_error(
    y_test,
    linear_prediction
)

linear_r2 = r2_score(
    y_test,
    linear_prediction
)


ridge_mse = mean_squared_error(
    y_test,
    ridge_prediction
)

ridge_r2 = r2_score(
    y_test,
    ridge_prediction
)


lasso_mse = mean_squared_error(
    y_test,
    lasso_prediction
)

lasso_r2 = r2_score(
    y_test,
    lasso_prediction
)


# ------------------------------------------------
# 9. Display Results in Table
# ------------------------------------------------

results = [
    [
        "Linear Regression",
        "-",
        round(linear_mse, 3),
        round(linear_r2, 3)
    ],
    [
        "Ridge Regression",
        ridge_cv.best_params_["alpha"],
        round(ridge_mse, 3),
        round(ridge_r2, 3)
    ],
    [
        "Lasso Regression",
        lasso_cv.best_params_["alpha"],
        round(lasso_mse, 3),
        round(lasso_r2, 3)
    ]
]


print("\n========== Model Performance Comparison ==========\n")


print(
    tabulate(
        results,
        headers=[
            "Model",
            "Best Alpha",
            "MSE",
            "R2 Score"
        ],
        tablefmt="grid"
    )
)


# ------------------------------------------------
# 10. Best Model Comparison
# ------------------------------------------------

model_names = [
    "Linear Regression",
    "Ridge Regression",
    "Lasso Regression"
]


mse_values = [
    linear_mse,
    ridge_mse,
    lasso_mse
]


r2_values = [
    linear_r2,
    ridge_r2,
    lasso_r2
]


print("\nBest Model Based on MSE:")
print(
    model_names[np.argmin(mse_values)]
)


print("\nBest Model Based on R2 Score:")
print(
    model_names[np.argmax(r2_values)]
)


# ------------------------------------------------
# 11. Bar Chart Visualization
# ------------------------------------------------

plt.figure(figsize=(12, 5))


# MSE Bar Chart

plt.subplot(1, 2, 1)

plt.bar(
    model_names,
    mse_values,
    color=[
        "crimson",
        "pink",
        "lavender"
    ]
)

plt.title("MSE Comparison")
plt.ylabel("Mean Squared Error")

plt.xticks(
    rotation=45,
    ha="right"
)



# R2 Score Bar Chart

plt.subplot(1, 2, 2)

plt.bar(
    model_names,
    r2_values,
    color=[
        "crimson",
        "pink",
        "lavender"
    ]
)

plt.title("R2 Score Comparison")
plt.ylabel("R2 Score")

plt.xticks(
    rotation=45,
    ha="right"
)
plt.tight_layout()
plt.show()