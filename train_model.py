import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("diet_dataset.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Show column names for confirmation
print("Cleaned column names:")
print(df.columns.tolist())

# Split features and target
X = df.drop('Diet_Label', axis=1)
y = df['Diet_Label']

# Encode labels
y_encoded, uniques = pd.factorize(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate accuracy
accuracy = model.score(X_test, y_test)
print(f"✅ Model trained! Accuracy: {accuracy:.2f}")

# Save model
with open("diet_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save label mapping
diet_mapping = {index: label for index, label in enumerate(uniques)}
with open("diet_mapping.pkl", "wb") as f:
    pickle.dump(diet_mapping, f)

print("✅ Model and mapping saved successfully!")
