import json
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from config import DATASET_DIR, MODEL_PATH, CLASS_PATH, IMG_SIZE, BATCH_SIZE, RESULT_DIR


def test_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_PATH):
        raise FileNotFoundError("Trained model not found. Run `python train.py` first.")

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    val_dir = os.path.join(DATASET_DIR, "cats_and_dogs_filtered", "validation")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError("Validation dataset missing. Run `python train.py` first.")

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    print("\\nEvaluating model...")
    loss, accuracy = model.evaluate(val_ds, verbose=1)
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")

    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    print("\\nClassification report:")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(cm, display_labels=class_names)
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    output_path = os.path.join(RESULT_DIR, "confusion_matrix.png")
    plt.savefig(output_path)
    plt.show()
    print(f"Confusion matrix saved to: {output_path}")


if __name__ == "__main__":
    test_model()
