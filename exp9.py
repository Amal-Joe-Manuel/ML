import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_excel(r"C:\Users\student\Desktop\Folder\Online Retail.xlsx")

# 2. Preprocessing
df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# 3. Total transaction amount
df["Amount"] = df["Quantity"] * df["UnitPrice"]

# 4. Customer-level features
customer = df.groupby("CustomerID").agg(
    TotalSpend=("Amount", "sum"),
    Frequency=("InvoiceNo", "nunique"),
    Quantity=("Quantity", "sum"),
    Products=("StockCode", "nunique")
).reset_index()

# 5. Create customer segments
customer["Segment"] = pd.qcut(
    customer["TotalSpend"],
    3,
    labels=["Low", "Medium", "High"]
)

print(customer.head())
print("\nSegment Distribution:")
print(customer["Segment"].value_counts())

# 6. Features and target
X = customer[["TotalSpend", "Frequency", "Quantity", "Products"]]
y = customer["Segment"]

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. ID3 Decision Tree (Entropy)
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# 9. Prediction and evaluation
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 10. Visualize Decision Tree
plt.figure(figsize=(12, 7))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True
)
plt.title("Customer Segmentation using ID3")
plt.show()

# 11. Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

importance.plot(kind="bar", title="Feature Importance")
plt.ylabel("Importance")
plt.show()
