import os

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 8
FINE_TUNE_EPOCHS = 5

DATASET_URL = (
    "https://storage.googleapis.com/"
        "tensorflow-1-public/course2/cats_and_dogs_filtered.zip"

)

DATASET_DIR = "dataset"
MODEL_DIR = "models"
RESULT_DIR = "results"

MODEL_PATH = os.path.join(MODEL_DIR, "cats_dogs_model.keras")
CLASS_PATH = os.path.join(MODEL_DIR, "class_names.json")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
