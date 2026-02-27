
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load datasets
diabetes_data = pd.read_csv("diabetes.csv")
heart_data = pd.read_csv("heart.csv")

# ---------------- Diabetes Model ----------------
X = diabetes_data.drop("Outcome", axis=1)
y = diabetes_data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

diabetes_model = RandomForestClassifier()
diabetes_model.fit(X_train, y_train)

joblib.dump(diabetes_model, "diabetes_model.pkl")

# ---------------- Heart Model ----------------
X = heart_data.drop("target", axis=1)
y = heart_data["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

heart_model = RandomForestClassifier()
heart_model.fit(X_train, y_train)

joblib.dump(heart_model, "heart_model.pkl")

print("Models trained and saved successfully!")
