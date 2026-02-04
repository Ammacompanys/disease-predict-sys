import pandas as pd

# Load raw dataset
df = pd.read_csv("questionnaire_dataset.csv")

print("Original disease labels:")
print(df["disease"].value_counts())

# Fix wrong disease names
df["disease"] = df["disease"].replace({
    "hear": "Hypertension",
    "Heart": "Hypertension",
    "bp": "Hypertension"
})

# Drop rows with missing values
df = df.dropna()

# Ensure all feature columns are numeric
feature_cols = df.columns.drop("disease")
df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")

# Drop rows with conversion errors
df = df.dropna()

print("\nCorrected disease labels:")
print(df["disease"].value_counts())

# Save cleaned dataset
df.to_csv("clean_questionnaire_dataset.csv", index=False)

print("\nDataset cleaned and saved as clean_questionnaire_dataset.csv")
