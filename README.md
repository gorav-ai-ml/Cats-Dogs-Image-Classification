# AI Pretrained Model Project — Cats vs Dogs

A modular image-classification project using ImageNet-pretrained MobileNetV2,
transfer learning, fine-tuning, evaluation, and prediction.

## 1. Requirements
- Windows 10/11 (or another OS with Python support)
- Python 3.11 recommended
- VS Code and its Python extension
- Internet connection for dataset and pretrained weights

TensorFlow 2.20 may require a compatible Python version and supported hardware.
If installation fails, check the official TensorFlow installation guide.

## 2. Open in VS Code
Extract this ZIP, then open the `AI_Pretrained_Project` folder in VS Code.

Open Terminal → New Terminal.

### Windows PowerShell
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Train
```bash
python train.py
```
The script downloads and extracts the Cats vs Dogs sample dataset automatically,
loads ImageNet weights for MobileNetV2, trains the classifier head, fine-tunes
selected layers, and saves the model.

## 4. Test / Evaluate
```bash
python test.py
```
This evaluates on the dataset's validation split and prints accuracy,
precision, recall, F1-score, and a confusion matrix.

Note: this is validation-set evaluation, not a separate independent test set.

## 5. Predict a new image
Put an image (for example `my_dog.jpg`) in this project folder, then run:
```bash
python predict.py my_dog.jpg
```
Windows paths with spaces should be quoted:
```bash
python predict.py "C:\\Users\\YourName\\Pictures\\my dog.jpg"
```

## Output
- `models/cats_dogs_model.keras` — trained model
- `models/class_names.json` — class labels
- `results/accuracy.png` — training/validation accuracy plot
- `results/confusion_matrix.png` — evaluation confusion matrix

## Project files
- `config.py`: common settings and paths
- `model.py`: pretrained architecture and fine-tuning setup
- `train.py`: dataset download, training, fine-tuning, saving
- `test.py`: evaluation metrics and confusion matrix
- `predict.py`: prediction for a new image
