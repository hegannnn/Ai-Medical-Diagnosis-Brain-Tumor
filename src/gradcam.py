import numpy as np
import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("../results/brain_tumor_model.keras")

# Build model once (important for Grad-CAM)
model.predict(np.zeros((1,128,128,1), dtype=np.float32))

# Correctly find and access the last convolutional layer 

# Get the submodel that contains the named layers
try:
    submodel = model.get_layer("brain_tumor_cnn")
except ValueError:
    # If the submodel isn't named 'brain_tumor_cnn', assume the top-level model is the one.
    submodel = model 

# Find last convolutional layer name within the submodel
last_conv_layer_name = None
for layer in reversed(submodel.layers):
    # Check if the layer is a Conv2D layer
    if "conv2d" in layer.name.lower() or isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer_name = layer.name
        break

if last_conv_layer_name is None:
    raise ValueError("No conv layer found in the submodel")
print("Using last conv layer:", last_conv_layer_name)

#  Grad-CAM function
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    # Get the submodel first, matching the logic above
    try:
        submodel = model.get_layer("brain_tumor_cnn")
    except ValueError:
        submodel = model 
        
    conv_layer = submodel.get_layer(last_conv_layer_name)

    grad_model = tf.keras.models.Model(
        # Use the top-level model's input
        [model.inputs],
        # Use the submodel's conv layer output and the top-level model's output
        [conv_layer.output, model.output] 
    )
    with tf.GradientTape() as tape:
        # Pass the input through the grad_model
        conv_outputs, predictions = grad_model(img_array)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]
        
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = tf.image.resize(tf.expand_dims(heatmap, -1), (128, 128)).numpy().squeeze()
    return heatmap


# Run Grad-CAM on a sample test image
img_path = "../data/brain_tumor_dataset/yes/Y1.jpg" 
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Handle potential image loading failure
if img is None:
    raise FileNotFoundError(f"Image not found at {img_path}. Please check your data directory.")
    
img = cv2.resize(img, (128,128)) / 255.0
x = np.expand_dims(img, axis=(0,-1))

# Generate heatmap
# Pass the correct layer name: last_conv_layer_name
heatmap = make_gradcam_heatmap(x, model, last_conv_layer_name) 

# Overlay
heat = (heatmap * 255).astype("uint8")
heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
overlay = cv2.addWeighted(cv2.cvtColor((img*255).astype("uint8"), cv2.COLOR_GRAY2BGR), 
                          0.6, heat_color, 0.4, 0)

# Save results
os.makedirs("../results/gradcam", exist_ok=True)
cv2.imwrite("../results/gradcam/gradcam_output.png", overlay)
print("Grad-CAM saved at ../results/gradcam/gradcam_output.png")

# Show
plt.imshow(overlay[..., ::-1])
plt.title("Grad-CAM Overlay")
plt.axis("off")
plt.show()