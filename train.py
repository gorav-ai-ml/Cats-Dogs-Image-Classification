import json
import os
import zipfile
import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    DATASET_URL, DATASET_DIR, MODEL_PATH, CLASS_PATH,
    IMG_SIZE, BATCH_SIZE, EPOCHS, FINE_TUNE_EPOCHS, RESULT_DIR
)
from model import create_model, fine_tune_model


def download_and_extract_dataset():
    """Download the public Cats vs Dogs sample dataset once and extract it."""
    expected_dir = os.path.join(DATASET_DIR, "cats_and_dogs_filtered")
    if os.path.isdir(os.path.join(expected_dir, "train")) and os.path.isdir(
        os.path.join(expected_dir, "validation")
    ):
        print("Dataset already exists; skipping download.")
        return expected_dir

    os.makedirs(DATASET_DIR, exist_ok=True)
    zip_path = tf.keras.utils.get_file(
        fname="cats_and_dogs_filtered.zip",
        origin=DATASET_URL,
        cache_dir=".",
        cache_subdir=DATASET_DIR
    )

    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATASET_DIR)

    if not os.path.isdir(os.path.join(expected_dir, "train")):
        raise FileNotFoundError(
            "Dataset extraction did not create the expected train folder."
        )
    return expected_dir


def load_datasets(dataset_path):
    train_dir = os.path.join(dataset_path, "train")
    val_dir = os.path.join(dataset_path, "validation")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=42
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    class_names = train_ds.class_names
    if class_names != val_ds.class_names:
        raise ValueError("Training and validation class folders do not match.")

    return (
        train_ds.prefetch(tf.data.AUTOTUNE),
        val_ds.prefetch(tf.data.AUTOTUNE),
        class_names
    )


def plot_training_history(history1, history2):
    accuracy = history1.history.get("accuracy", []) + history2.history.get("accuracy", [])
    val_accuracy = history1.history.get("val_accuracy", []) + history2.history.get("val_accuracy", [])

    plt.figure(figsize=(8, 5))
    plt.plot(accuracy, label="Training accuracy")
    plt.plot(val_accuracy, label="Validation accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "accuracy.png"))
    plt.close()


def train():
    tf.random.set_seed(42)

    print("\\n[1/6] Downloading / checking dataset...")
    dataset_path = download_and_extract_dataset()

    print("\\n[2/6] Loading images...")
    train_ds, val_ds, class_names = load_datasets(dataset_path)
    print("Classes:", class_names)

    print("\\n[3/6] Building pretrained model...")
    model, base_model = create_model(num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]

    print("\\n[4/6] Transfer learning...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("\\n[5/6] Fine-tuning...")
    model = fine_tune_model(model, base_model)
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks
    )

    print("\\n[6/6] Saving model and class labels...")
    model.save(MODEL_PATH)
    with open(CLASS_PATH, "w", encoding="utf-8") as file:
        json.dump(class_names, file)

    plot_training_history(history1, history2)
    print(f"\\nTraining complete. Model saved to: {MODEL_PATH}")
    print(f"Accuracy graph saved to: {os.path.join(RESULT_DIR, 'accuracy.png')}")


if __name__ == "__main__":
    train()
