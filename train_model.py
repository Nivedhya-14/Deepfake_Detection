import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

DATASET = "dataset"
IMG_SIZE = 128

X, y = [], []

def extract_hog(image):
    features = hog(image, orientations=12, pixels_per_cell=(8,8),
                   cells_per_block=(3,3), block_norm='L2-Hys')
    return features

for label, folder in enumerate(["real", "fake"]):
    path = os.path.join(DATASET, folder)
    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        features = extract_hog(image)
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

svm = SVC(probability=True)
rf = RandomForestClassifier()

svm.fit(X_train, y_train)
rf.fit(X_train, y_train)
# ================== TESTING SECTION ==================

print("\n===== SVM RESULTS =====")
svm_pred = svm.predict(X_test)
print("Accuracy:", accuracy_score(y_test, svm_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, svm_pred))
print("Classification Report:\n", classification_report(y_test, svm_pred))

print("\n===== RANDOM FOREST RESULTS =====")
rf_pred = rf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("Classification Report:\n", classification_report(y_test, rf_pred))


os.makedirs("models", exist_ok=True)
joblib.dump(svm, "models/svm_model.pkl")
joblib.dump(rf, "models/rf_model.pkl")

print("Models trained & saved!")
