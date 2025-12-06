import numpy as np
import tensorflow as tf
from model import build_model
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import os
import json

# Load Preprocessed Data 
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# One-hot encode
y_train = to_categorical(y_train, num_classes=2)
y_test = to_categorical(y_test, num_classes=2)

# Build Model 
model = build_model(input_shape=(128, 128, 1))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train Model 
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    callbacks=[early_stop]
)

# Ensure results directory exists
os.makedirs("../results", exist_ok=True)

# Save Model & History 
model.save("../results/brain_tumor_model.keras")
print(" Training complete. Model saved.")

with open("../results/history.json", "w") as f:
    json.dump(history.history, f)
print(" Training history saved.")

# Save Training Graphs 

# Accuracy curve
plt.figure()
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("../results/accuracy_curve.png", dpi=150)
plt.close()

# Loss curve
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("../results/loss_curve.png", dpi=150)
plt.close()

print(" Saved accuracy_curve.png and loss_curve.png to ../results/")

# Final Evaluation 
loss, acc = model.evaluate(X_test, y_test, verbose=2)
print(f" Final Test Accuracy: {acc:.2f}, Test Loss: {loss:.2f}")
