# iris_classification_with_graphs.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
data = pd.read_csv("iris.csv")  # Ensure iris.csv is in the same folder

print("First 5 Rows of Dataset:")
print(data.head(), "\n")

# -----------------------------
# Step 2: Features (X) and Labels (y)
# -----------------------------
X = data.drop("species", axis=1)   # Input features
y = data["species"]                # Target labels

# Encode species names into numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Encoded Species Mapping:", dict(zip(encoder.classes_, encoder.transform(encoder.classes_))), "\n")

# -----------------------------
# Step 3: Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Train Logistic Regression Model
# -----------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# -----------------------------
# Step 5: Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Step 6: Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=encoder.classes_)

print("Accuracy on Test Data:", accuracy)
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

# -----------------------------
# Step 7: Predictions for All Rows
# -----------------------------
all_preds = model.predict(X)
all_pred_labels = encoder.inverse_transform(all_preds)

data["Predicted_Species"] = all_pred_labels

print("\nFirst 10 Predictions on Full Dataset:")
print(data.head(10))

# -----------------------------
# Step 8: Visualization of Flower Separation
# -----------------------------

# Pairplot: all features compared, colored by species
sns.pairplot(data, hue="species", diag_kind="kde", palette="Set2")
plt.suptitle("Iris Flower Feature Distribution by Species", y=1.02)
plt.show()

# Sepal vs Petal visualization
plt.figure(figsize=(8,6))
sns.scatterplot(
    x="sepal_length", y="petal_length",
    hue="species", style="species",
    data=data, palette="Set1", s=80
)
plt.title("Iris Species Separation (Sepal Length vs Petal Length)")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
