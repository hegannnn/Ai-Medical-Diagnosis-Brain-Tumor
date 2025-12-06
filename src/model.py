import tensorflow as tf
from tensorflow.keras import layers, models  # type: ignore[import]

def build_model(input_shape=(128, 128, 1)):
    model = models.Sequential(name="brain_tumor_cnn")

    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name="conv_1"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_1"))

    model.add(layers.Conv2D(64, (3, 3), activation='relu', name="conv_2"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_2"))

    model.add(layers.Conv2D(128, (3, 3), activation='relu', name="conv_3"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_3"))

    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(128, activation='relu', name="dense_1"))
    model.add(layers.Dropout(0.5, name="dropout"))
    model.add(layers.Dense(2, activation='softmax', name="output"))

    return model
