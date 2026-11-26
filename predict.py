import argparse
import json
import os
import numpy as np
import tensorflow as tf

from config import MODEL_PATH, CLASS_PATH, IMG_SIZE


def predict_image(image_path):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not os.path.isfile(MODEL_PATH) or not os.path.isfile(CLASS_PATH):
        raise FileNotFoundError("Model missing. Run `python train.py` first.")

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    image = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    best_index = int(np.argmax(probabilities))

    print("\\n========== PREDICTION RESULT ==========")
    print(f"Image: {image_path}")
    print(f"Predicted class: {class_names[best_index]}")
    print(f"Confidence: {probabilities[best_index] * 100:.2f}%")
    print("\\nClass probabilities:")
    for name, score in zip(class_names, probabilities):
        print(f"  {name}: {score * 100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict cat or dog from an image.")
    parser.add_argument("image_path", help="Path to a JPG/PNG image")
    args = parser.parse_args()
    predict_image(args.image_path)
