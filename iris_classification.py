
# IRIS FLOWER CLASSIFICATION PROJECT

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 2. Load dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"

df = pd.read_csv(url)

# Save dataset locally
df.to_csv("iris.csv", index=False)

print("Dataset Loaded Successfully!")
print(df.head())

# 3. Explore dataset
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# 4. Exploratory Data Analysis - Pairplot
sns.pairplot(df, hue="species")
plt.suptitle("Iris Dataset Pairplot", y=1.02)
plt.savefig("pairplot.png")
plt.show()

# 5. Separate features and target
X = df.drop("species", axis=1)
y = df["species"]

print("\nFeatures:")
print(X.head())

print("\nTarget Classes:")
print(y.unique())

# 6. Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 7. Feature Scaling using StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

# 8. Train Logistic Regression Model
log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train_scaled, y_train)

log_predictions = log_model.predict(X_test_scaled)

print("\nLogistic Regression Training Completed!")

# 9. Train Decision Tree Model
tree_model = DecisionTreeClassifier(
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

print("\nDecision Tree Training Completed!")

# 10. Evaluate models
models = {
    "Logistic Regression": log_predictions,
    "Decision Tree": tree_predictions
}

results = []

for model_name, predictions in models.items():

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, average="weighted"
    )

    recall = recall_score(
        y_test, predictions, average="weighted"
    )

    f1 = f1_score(
        y_test, predictions, average="weighted"
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n-----------------------------")
    print(model_name)
    print("-----------------------------")

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

# 11. Compare models
results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(results_df)

# 12. Plot model comparison
results_df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# 13. Confusion Matrix - Logistic Regression
cm_log = confusion_matrix(
    y_test, log_predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm_log,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=y.unique(),
    yticklabels=y.unique()
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("logistic_confusion_matrix.png")
plt.show()

# 14. Confusion Matrix - Decision Tree
cm_tree = confusion_matrix(
    y_test, tree_predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm_tree,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=y.unique(),
    yticklabels=y.unique()
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("decision_tree_confusion_matrix.png")
plt.show()

# 15. Decision Boundary Visualization
# Using only Petal Length and Petal Width
# for easy visualization

X_visual = df[[
    "petal_length",
    "petal_width"
]]

y_visual = df["species"]

visual_scaler = StandardScaler()

X_visual_scaled = visual_scaler.fit_transform(X_visual)

visual_model = LogisticRegression(max_iter=1000)

visual_model.fit(X_visual_scaled, y_visual)

# Create mesh grid
x_min, x_max = X_visual_scaled[:, 0].min() - 1, \
                X_visual_scaled[:, 0].max() + 1

y_min, y_max = X_visual_scaled[:, 1].min() - 1, \
                X_visual_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

# Predict for grid points
Z = visual_model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(9, 6))

# Plot decision boundary
plt.figure(figsize=(9, 6))

plt.contourf(
    xx, yy, Z,
    alpha=0.3
)

# Scatter original data
sns.scatterplot(
    x=X_visual_scaled[:, 0],
    y=X_visual_scaled[:, 1],
    hue=y,
    palette="viridis",
    s=60
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Decision Boundary - Iris Classification")
plt.legend()
plt.savefig("decision_boundary.png")
plt.show()

# Scatter original data
sns.scatterplot(
    x=X_visual_scaled[:, 0],
    y=X_visual_scaled[:, 1],
    hue=y_visual,
    palette="bright",
    s=70
)

plt.title("Iris Classification Decision Boundary")
plt.xlabel("Petal Length (Scaled)")
plt.ylabel("Petal Width (Scaled)")
plt.tight_layout()
plt.savefig("decision_boundary.png")
plt.show()

print("\nPROJECT COMPLETED SUCCESSFULLY!")
