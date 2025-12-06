import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Paths
DATA_DIR = "../data/brain_tumor_dataset"
CATEGORIES = ["no", "yes"]   # 0 = no tumor, 1 = tumor
IMG_SIZE = 128

data = []
labels = []

for category in CATEGORIES:
    path = os.path.join(DATA_DIR, category)
    class_idx = CATEGORIES.index(category)
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print("Skipping invalid image:", img_path)
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img)
            labels.append(class_idx)
        except Exception as e:
            print("Error processing", img_path, "->", e)

X = np.array(data, dtype="float32").reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
y = np.array(labels, dtype="int64")

print("Total images:", X.shape[0])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print("Preprocessing complete. Saved X_train/X_test/y_train/y_test in src/")
