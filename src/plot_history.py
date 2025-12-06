import json
import matplotlib.pyplot as plt

with open("../results/history.json", "r") as f:
    history = json.load(f)

plt.figure(figsize=(10,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history['accuracy'], label='train_acc')
plt.plot(history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Model Accuracy")

# Loss
plt.subplot(1,2,2)
plt.plot(history['loss'], label='train_loss')
plt.plot(history['val_loss'], label='val_loss')
plt.legend()
plt.title("Model Loss")

plt.show()
