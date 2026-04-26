import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
from xgboost import XGBClassifier
import joblib
import os

# Load features
X = np.load("X_video.npy")
y = np.load("y_video.npy")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# XGBoost Model
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)


accuracy = model.score(X_test, y_test)
print("🎯 XGBoost Video Accuracy:", accuracy)
# ================= TESTING SECTION =================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n===== XGBOOST VIDEO MODEL RESULTS =====")

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ROC-AUC
print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

# Save model
os.makedirs("video_models", exist_ok=True)
joblib.dump(model, "video_models/xgb_video.pkl")

print("✅ Model saved as video_models/xgb_video.pkl")
