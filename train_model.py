from build_dataset import build_dataset
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# =========================
# 1. Load Dataset
# =========================
dataset_path = "dataset"

print("Building dataset...")

X, y = build_dataset(dataset_path)

print("Total samples:", len(X))

# =========================
# 2. Split Dataset
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# =========================
# 3. Normalize Features
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 4. Train Model
# =========================
print("Training model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

print("Training selesai")

# =========================
# 5. Prediction
# =========================
pred = model.predict(X_test)

# =========================
# 6. Evaluation
# =========================
acc = accuracy_score(y_test, pred)

print("\nAccuracy:", acc)

cm = confusion_matrix(y_test, pred)

print("\nConfusion Matrix:")
print(cm)

# =========================
# 7. Save Model
# =========================
joblib.dump(model, "voice_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel saved as voice_model.pkl")
print("Scaler saved as scaler.pkl")