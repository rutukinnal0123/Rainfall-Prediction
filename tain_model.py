import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("data/Rainfall.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower()

# Clean target column
data["rainfall"] = data["rainfall"].str.strip().str.lower()
data["rainfall"] = data["rainfall"].map({"no": 0, "yes": 1})

# Remove missing target values
data = data.dropna(subset=["rainfall"])

# Select features (same features used in predict.py)
features = ["cloud", "humidity", "sunshine", "windspeed", "dewpoint"]

X = data[features]
y = data["rainfall"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("=" * 50)
print("Model Performance")
print("=" * 50)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")

print("Classification Report")
print(classification_report(y_test, y_pred))

print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

# Save model
with open("model/logistic_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save scaler
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nModel saved to model/logistic_model.pkl")
print("Scaler saved to model/scaler.pkl")
