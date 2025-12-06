# predict.py
import os
import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "../results/brain_tumor_model.keras"   # adjust if needed
IMG_SIZE = 128   # must match your preprocess.py size
CLASSES = ["no_tumor", "tumor"]

def load_and_preprocess(path, img_size=IMG_SIZE):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)   # (H,W,1)
    img = np.expand_dims(img, axis=0)    # (1,H,W,1)
    return img

def predict_image(img_path):
    model = tf.keras.models.load_model(MODEL_PATH)
    x = load_and_preprocess(img_path)
    probs = model.predict(x)[0]      # (2,) for softmax
    pred_idx = int(np.argmax(probs))
    return {"path": img_path, "class": CLASSES[pred_idx], "probs": probs.tolist()}

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    img_path = sys.argv[1]
    out = predict_image(img_path)
    print(f"Image: {out['path']}")
    print(f"Predicted class: {out['class']}")
    print(f"Probabilities: {out['probs']}")
