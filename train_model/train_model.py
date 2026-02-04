import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load 15-feature dataset
df = pd.read_csv("pp_questionnaire_dataset_15.csv")

# Separate features and target
X = df.drop("disease", axis=1)   # 15 features
y = df["disease"]

print("Total features used:", X.shape[1])
print("Feature names:", X.columns.tolist())

# Save feature names for Streamlit later
joblib.dump(X.columns.tolist(), "features_15.pkl")

# Unique diseases
diseases = y.unique()
print("Diseases found:", diseases)

# Train one model per disease
for disease in diseases:
    print(f"\nTraining model for: {disease}")

    # Binary target for this disease
    y_binary = (y == disease).astype(int)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42
    )

    # Model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy for {disease}: {acc*100:.2f}%")

    # Save model
    filename = f"{disease}_model.pkl"
    joblib.dump(model, filename)
    print(f"Saved: {filename}")

print("\nAll 15-feature models trained successfully.")
