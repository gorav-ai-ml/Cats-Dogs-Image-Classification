import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from config import IMG_SIZE


def create_model(num_classes):
    """Create a transfer-learning classifier using ImageNet MobileNetV2."""
    print("Loading ImageNet-pretrained MobileNetV2...")

    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    # MobileNetV2 expects pixels scaled to [-1, 1].
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="cats_dogs_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model


def fine_tune_model(model, base_model):
    """Unfreeze selected upper layers and recompile with a small learning rate."""
    print("Preparing MobileNetV2 for fine-tuning...")
    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # BatchNormalization layers remain frozen for stable small-dataset training.
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
