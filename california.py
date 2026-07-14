import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing

X, y = fetch_california_housing(return_X_y=True)
X = X[:, 2]
X, y = X[X < 15], y[X < 15]
np.random.seed(42)
i = np.random.permutation(len(y))
n = int(.8 * len(y))
X_tr, X_te, y_tr, y_te = X[i[:n]], X[i[n:]], y[i[:n]], y[i[n:]]
mu, sig = X_tr.mean(), X_tr.std()
Xs = (X_tr - mu) / sig
t0 = t1 = 0

for _ in range(3000):
    e = t0 + t1 * Xs - y_tr
    t0 -= .01 * 2 * e.mean()
    t1 -= .01 * 2 * (e * Xs).mean()
gd_slope = t1 / sig
gd_int = t0 - t1 * mu / sig

A = np.c_[np.ones(len(X_tr)), X_tr]
theta = np.linalg.inv(A.T @ A) @ A.T @ y_tr
ne_int, ne_slope = theta
plt.style.use("seaborn-v0_8-whitegrid")
line = [X_te.min(), X_te.max()]

def plot(title, b, m, c, style="-"):
    pred = b + m * X_te
    mse = np.mean((y_te - pred) ** 2)
    r2 = 1 - np.sum((y_te - pred)**2) / np.sum((y_te - y_te.mean())**2)

    plt.figure(figsize=(7, 4.5))
    plt.scatter(X_te, y_te, color="royalblue", alpha=.3, edgecolors="w")
    plt.plot(line, b + m*np.array(line), c, ls=style, lw=3)
    plt.title(f"{title}\nMSE: {mse:.4f} | R²: {r2:.4f}", fontweight="bold")
    plt.xlabel("Average Rooms")
    plt.ylabel("House Price")
    plt.grid(True, ls="--", color="darkgray", alpha=.5)
plot("Method A: Gradient Descent", gd_int, gd_slope, "crimson")
plot("Method B: Normal Equation", ne_int, ne_slope, "darkorange", "--")
plt.show()
