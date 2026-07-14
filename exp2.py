import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
df = pd.read_csv(url)

print("First 5 rows of the dataset:")
print(df.head())

# Remove missing values
df.dropna(inplace=True)

# Feature and target
X = df[["displacement"]]
y = df["mpg"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Linear Regression
# -----------------------------
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_linear = linear_model.predict(X_test)

linear_mse = mean_squared_error(y_test, y_pred_linear)
linear_r2 = r2_score(y_test, y_pred_linear)

print("\nLinear Regression")
print("-----------------")
print("Mean Squared Error :", linear_mse)
print("R2 Score :", linear_r2)

# -----------------------------
# Polynomial Regression
# -----------------------------
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_pred_poly = poly_model.predict(X_test_poly)

poly_mse = mean_squared_error(y_test, y_pred_poly)
poly_r2 = r2_score(y_test, y_pred_poly)

print("\nPolynomial Regression (Degree = 2)")
print("----------------------------------")
print("Mean Squared Error :", poly_mse)
print("R2 Score :", poly_r2)

# -----------------------------
# Plotting
# -----------------------------
X_plot = np.linspace(
    X["displacement"].min(),
    X["displacement"].max(),
    300
).reshape(-1, 1)

# Linear prediction
y_plot_linear = linear_model.predict(X_plot)

# Polynomial prediction
X_plot_poly = poly.transform(X_plot)
y_plot_poly = poly_model.predict(X_plot_poly)

plt.figure(figsize=(12, 5))

# -----------------------------
# Linear Regression Plot
# -----------------------------
plt.subplot(1, 2, 1)
plt.scatter(X, y, color="blue", alpha=0.6, label="Data")
plt.plot(X_plot, y_plot_linear, color="red", linewidth=2, label="Linear Fit")

plt.xlabel("Displacement")
plt.ylabel("MPG")
plt.title("Linear Regression")
plt.legend()

# Display MSE and R²
plt.text(
    0.05,
    0.95,
    f"MSE = {linear_mse:.2f}\nR² = {linear_r2:.2f}",
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.8, edgecolor="black")
)

# -----------------------------
# Polynomial Regression Plot
# -----------------------------
plt.subplot(1, 2, 2)
plt.scatter(X, y, color="blue", alpha=0.6, label="Data")
plt.plot(X_plot, y_plot_poly, color="green", linewidth=2, label="Polynomial Fit")

plt.xlabel("Displacement")
plt.ylabel("MPG")
plt.title("Polynomial Regression (Degree = 2)")
plt.legend()

# Display MSE and R²
plt.text(
    0.05,
    0.95,
    f"MSE = {poly_mse:.2f}\nR² = {poly_r2:.2f}",
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.8, edgecolor="black")
)

plt.tight_layout()
plt.show()

# -----------------------------
# Performance Comparison
# -----------------------------
print("\nPerformance Comparison")
print("----------------------")
print(f"Linear Regression     -> MSE: {linear_mse:.3f}, R²: {linear_r2:.3f}")
print(f"Polynomial Regression -> MSE: {poly_mse:.3f}, R²: {poly_r2:.3f}")

if poly_r2 > linear_r2:
    print("\nPolynomial Regression performs better than Linear Regression.")
elif poly_r2 < linear_r2:
    print("\nLinear Regression performs better than Polynomial Regression.")
else:
    print("\nBoth models perform equally well.")