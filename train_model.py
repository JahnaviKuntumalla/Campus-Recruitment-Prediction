import pandas as pd
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Load dataset
df = pd.read_csv("Placement_Data_Full_Class.csv")


# Select features that are available in the dataset
features = [
    "gender",
    "ssc_p",
    "hsc_p",
    "workex"
]

target = "status"


# Convert Gender into numbers
df["gender"] = df["gender"].map({
    "M": 1,
    "F": 0
})


# Convert Work Experience into numbers
df["workex"] = df["workex"].map({
    "Yes": 1,
    "No": 0
})


# Convert Placement Status into numbers
df["status"] = df["status"].map({
    "Placed": 1,
    "Not Placed": 0
})


# Remove missing values
df = df.dropna(subset=features + [target])


# Input and output
X = df[features]
y = df[target]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Create Decision Tree model
model = DecisionTreeClassifier(
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Check accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Decision Tree model trained successfully!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")


# Save model
with open("placement_model.pkl", "wb") as file:
    pickle.dump(model, file)


print("Model saved as placement_model.pkl")