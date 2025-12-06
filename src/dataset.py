import tensorflow as tf
import numpy as np
from sklearn.model_selection import train_test_split
import os

# Path to dataset folder
DATA_DIR = "../data"   

# Load dataset directly from folders
dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    labels="inferred",       # folder names = labels
    label_mode="int",        # integer labels
    image_size=(150, 150),   # resize all images
    color_mode="grayscale",  # or "rgb" if your images are colored
    batch_size=None          # return as NumPy arrays instead of batches
)

# Convert dataset to numpy arrays
images = []
labels = []
for img, label in dataset:
    images.append(img.numpy())
    labels.append(label.numpy())

X = np.array(images)
y = np.array(labels)

print(f"Dataset loaded: {X.shape[0]} samples, image shape {X.shape[1:]}")

# Normalize pixel values (0–1 range)
X = X / 255.0

# Split into Train / Validation / Test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# Save splits for later use
np.save("../X_train.npy", X_train)
np.save("../y_train.npy", y_train)
np.save("../X_val.npy", X_val)
np.save("../y_val.npy", y_val)
np.save("../X_test.npy", X_test)
np.save("../y_test.npy", y_test)

print(" Dataset prepared and saved as .npy files")
