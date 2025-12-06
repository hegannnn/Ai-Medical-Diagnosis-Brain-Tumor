# src/inference.py
import sys
import numpy as np
import tensorflow as tf
import cv2

MODEL_PATH = "../results/brain_tumor_model.keras"
IMG_SIZE = 128
CLASSES = ["No Tumor", "Tumor"]

def load_and_preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=(0, -1))  # (1, H, W, 1)
    return img

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    model = tf.keras.models.load_model(MODEL_PATH)
    x = load_and_preprocess(img_path)

    probs = model.predict(x)[0]
    pred_idx = int(np.argmax(probs))
    print(f"Image: {img_path}")
    print(f"Predicted class: {CLASSES[pred_idx]}")
    print(f"Probabilities: {probs.tolist()}")
