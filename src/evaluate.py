import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = "../results/brain_tumor_model.keras"
CLASSES = ["no_tumor", "tumor"]

def load_test_arrays():
    X_test = np.load("X_test.npy")
    y_test = np.load("y_test.npy")   # shape (N,) labels 0/1
    return X_test, y_test

def evaluate():
    model = tf.keras.models.load_model(MODEL_PATH)
    X_test, y_test = load_test_arrays()

    preds = model.predict(X_test)
    y_pred = preds.argmax(axis=1)

    print("Classification report:\n")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    os.makedirs("../results", exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("../results/confusion_matrix.png", dpi=150)
    plt.close()

    print("Saved confusion_matrix.png in ../results/")

if __name__ == "__main__":
    evaluate()
