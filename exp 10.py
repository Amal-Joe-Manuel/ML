import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

# 1. Load Dataset
df = pd.read_csv(r"C:\Users\student\nandhana\adult.csv")
df = df.dropna()

# 2. Separate Features and Target
X = df.drop("income", axis=1)
y = df["income"]

# 3. One-Hot Encoding for Categorical Variables
X = pd.get_dummies(X, drop_first=True)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Logistic Regression Model
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# 6. Decision Tree Model
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# 7. Print Text Results
print("=== LOGISTIC REGRESSION ===")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("\nClassification Report:\n", classification_report(y_test, lr_pred))

print("=== DECISION TREE ===")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("\nClassification Report:\n", classification_report(y_test, dt_pred))

# 8. Calculate Metrics for Plotting
lr_acc = accuracy_score(y_test, lr_pred)
dt_acc = accuracy_score(y_test, dt_pred)

lr_p, lr_r, lr_f, _ = precision_recall_fscore_support(y_test, lr_pred, average='weighted')
dt_p, dt_r, dt_f, _ = precision_recall_fscore_support(y_test, dt_pred, average='weighted')

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
lr_scores = [lr_acc, lr_p, lr_r, lr_f]
dt_scores = [dt_acc, dt_p, dt_r, dt_f]

# 9. Plot Model Comparison Bar Chart
x_axis = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(9, 5))
plt.bar(x_axis - width/2, lr_scores, width=width, label='Logistic Regression', color='skyblue')
plt.bar(x_axis + width/2, dt_scores, width=width, label='Decision Tree', color='salmon')

plt.xticks(x_axis, metrics)
plt.ylabel('Score')
plt.ylim(0, 1.1)
plt.title('Performance Comparison: Logistic Regression vs Decision Tree')
plt.legend()
plt.tight_layout()
plt.show()