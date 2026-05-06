import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load dataset
df = pd.read_csv("data/churn.csv")

print("Dataset shape:", df.shape)
print(df.head())

# -------------------------
# 1. Handle missing values
# -------------------------
df = df.dropna()

# -------------------------
# 2. Encode categorical features
# -------------------------
label_encoders = {}

categorical_cols = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "gender"
]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -------------------------
# 3. Split features & target
# -------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# 4. Train Model
# -------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------
# 5. Predictions
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# 6. Evaluation
# -------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\n✅ Model Performance")
print("Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# # -------------------------
# # 7. Save model + encoders
# # -------------------------
joblib.dump(model, "models/churn_model.pkl")
joblib.dump(label_encoders, "models/encoders.pkl")

print("\n✅ Model and encoders saved successfully!")