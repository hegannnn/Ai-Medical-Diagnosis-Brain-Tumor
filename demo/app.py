import os
import io
import numpy as np
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model as keras_load_model  # type: ignore[import]

# Paths and constants
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "results", "brain_tumor_model.keras")

IMG_SIZE = 128
CLASSES = ["No Tumor", "Tumor"]

# Load Trained Model
@st.cache_resource
def load_trained_model():
    """Load the trained Keras model from disk (cached by Streamlit)."""
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file not found at:\n{MODEL_PATH}\n\n"
            "Please run `python src/train.py` from the src folder to train and save the model."
        )
        return None

    model = keras_load_model(MODEL_PATH)
    return model


# Preprocessing
def preprocess_pil(img_pil: Image.Image, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Convert PIL image to model input:
    - grayscale
    - resize to IMG_SIZE x IMG_SIZE
    - normalize to [0,1]
    - shape (1, H, W, 1)
    """
    img = img_pil.convert("L")  # grayscale
    img = img.resize((img_size, img_size))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))  # (1, H, W, 1)
    return arr


def predict_image(model, img_pil: Image.Image):
    """Run model prediction on a PIL image, return (pred_label, probs_array)."""
    x = preprocess_pil(img_pil)
    probs = model.predict(x)[0]  # shape (2,)
    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]
    return pred_label, probs


#  Streamlit ui
st.set_page_config(page_title="Brain Tumor Detector", layout="centered")

st.title("Brain Tumor Detector")
st.write(
    """
Upload a brain MRI image (**PNG/JPG**).  
The model will predict whether a **tumor** is present.
    """
)

# 🔹 IMPORTANT: call *load_trained_model*, NOT load_model
model = load_trained_model()
if model is None:
    st.stop()  # don't render the rest of the app if there is no model

uploaded = st.file_uploader("Upload MRI image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    # Read image
    image = Image.open(io.BytesIO(uploaded.read()))

    st.subheader("Input MRI")
    st.image(image, caption="Uploaded MRI", width="stretch")

    # Predict
    with st.spinner("Running prediction..."):
        pred_label, probs = predict_image(model, image)

    st.subheader("Prediction")
    prob_percent = float(probs[CLASSES.index(pred_label)] * 100.0)
    st.metric("Result", pred_label, delta=f"{prob_percent:.1f}%")

    st.subheader("Class Probabilities")
    probs_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    st.json(probs_dict)

else:
    st.info("Please upload a brain MRI image to get a prediction.")
