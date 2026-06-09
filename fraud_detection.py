import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Fraud Detection in Banking Project")

# Load dataset
df = pd.read_csv("creditcard.csv")

# Show first rows
print(df.head())

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Classification report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Fraud count graph
fraud_counts = df["Class"].value_counts()

plt.figure(figsize=(5,5))
plt.bar(fraud_counts.index.astype(str), fraud_counts.values)
plt.xlabel("Transaction Type")
plt.ylabel("Count")
plt.title("Fraud vs Normal Transactions")
plt.show()

print("Project completed successfully")