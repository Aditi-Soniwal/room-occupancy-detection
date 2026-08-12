import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("datatraining.txt")


X = data[["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]]


y = data["Occupancy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Predictions completed!")


accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")


print("\nClassification Report:")
print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Occupied", "Occupied"],
    yticklabels=["Not Occupied", "Occupied"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Room Occupancy Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

