import pandas as pd

# Load your original dataset
df = pd.read_csv("pp_questionnaire_dataset.csv")

# Create new features from existing ones

# Energy: based on dizziness and weight change
df["energy"] = df.apply(lambda x: 2 if (x["dizziness"]==2 or x["weight_change_new"]==2) 
                         else (1 if (x["dizziness"]==1 or x["weight_change_new"]==1) else 0), axis=1)

# Smoking: based on breathing difficulty
df["smoking"] = df["breathing"].apply(lambda x: 2 if x==2 else (1 if x==1 else 0))

# Alcohol: based on dizziness
df["alcohol"] = df["dizziness"].apply(lambda x: 2 if x==2 else (1 if x==1 else 0))

# Activity: based on weight change
df["activity"] = df["weight_change_new"].apply(lambda x: 2 if x==2 else (1 if x==1 else 0))

# Diet: based on thirst and night urination
df["diet"] = df.apply(lambda x: 2 if (x["thirst"]==2 and x["night_urination"]==2) 
                       else (1 if (x["thirst"]>=1 or x["night_urination"]>=1) else 0), axis=1)

# Chest tightness: based on breathing
df["chest_tightness"] = df["breathing"].apply(lambda x: 2 if x==2 else (1 if x==1 else 0))

# Skin: based on thirst
df["skin"] = df["thirst"].apply(lambda x: 2 if x==2 else (1 if x==1 else 0))

# Reorder columns to 15-feature format
final_df = df[[
    "thirst","energy","breathing","smoking","alcohol",
    "bp_history","family_diabetes","activity","diet",
    "swelling_new","night_urination","chest_tightness",
    "skin","weight_change_new","dizziness","disease"
]]

# Save new dataset
final_df.to_csv("pp_questionnaire_dataset_15.csv", index=False)

print("New 15-feature dataset created: pp_questionnaire_dataset_15.csv")
