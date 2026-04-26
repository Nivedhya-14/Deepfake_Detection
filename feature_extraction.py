import os
import cv2
import numpy as np
from skimage.feature import hog

DATASET = "dataset"
FRAME_GAP = 15
MAX_FRAMES = 40

X, y = [], []

def extract_features(video_path, label):
    cap = cv2.VideoCapture(video_path)
    frame_id = 0
    collected = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % FRAME_GAP == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (128, 128))

            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features = features / np.linalg.norm(features)

            X.append(features)
            y.append(label)

            collected += 1
            if collected >= MAX_FRAMES:
                break

        frame_id += 1

    cap.release()


for label, folder in enumerate(["real", "fake"]):
    path = os.path.join(DATASET, folder)
    for video in os.listdir(path):
        extract_features(os.path.join(path, video), label)

X = np.array(X)
y = np.array(y)

np.save("X_video.npy", X)
np.save("y_video.npy", y)

print("✅ HOG video features extracted")
print("X shape:", X.shape)
print("y shape:", y.shape)
