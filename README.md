# 🧠 Hybrid Image Classification System

A **production-ready**, multi-layer hybrid image classification pipeline that combines deep learning, clustering, and ensemble methods for maximum accuracy on datasets of 5,000–7,000 images.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Architecture — What Each Layer Does](#-architecture--what-each-layer-does)
3. [Project Structure](#-project-structure)
4. [Required Libraries](#-required-libraries)
5. [Installation](#-installation)
6. [Dataset Setup](#-dataset-setup)
7. [Training — Step by Step](#-training--step-by-step)
8. [Testing the Model](#-testing-the-model)
9. [FastAPI Server](#-fastapi-server)
10. [Real-Time Prediction](#-real-time-prediction)
11. [Model Export & Deployment](#-model-export--deployment)
12. [Configuration Reference](#-configuration-reference)

---

## 🔭 Project Overview

This system goes beyond a single CNN. It uses **five layers** working together:

```
Image → CNN Backbone → Feature Extraction → Clustering → Secondary Models → Fusion → Final Prediction
```

**Why a hybrid approach?**  
A single model might miss patterns. By combining a CNN's visual understanding with clustering structure, gradient boosting, and a meta-learner, we catch patterns that any single model would miss. This is especially effective for medium-sized datasets (5k–7k images) where a single large model tends to overfit.

---

## 🏗 Architecture — What Each Layer Does

### Layer 1: CNN Backbone (Feature Extractor)

- **What it does:** Looks at the image and extracts visual features (edges, textures, shapes, patterns).
- **Model:** EfficientNet-B0 (or ResNet18) from the `timm` library, pretrained on ImageNet.
- **Key details:**
  - First 60% of layers are **frozen** (we keep ImageNet knowledge).
  - Last 40% are **fine-tuned** on your data.
  - Dropout (0.4) prevents overfitting.
  - Label smoothing (0.1) makes the model less overconfident.
  - AdamW optimizer + ReduceLROnPlateau scheduler.
- **Output:** Two things — (1) class logits, (2) penultimate embeddings (feature vectors).

### Layer 2: Clustering (HDBSCAN)

- **What it does:** Groups similar images together based on their CNN features, discovering natural clusters in your data.
- **Process:**
  1. StandardScaler normalizes the features.
  2. PCA reduces dimensions (default: 128 components).
  3. HDBSCAN finds clusters without needing to specify the number of clusters.
- **Output:** For each image → cluster label + membership probability (2 extra features).

### Layer 3: Secondary Models

Three different models trained on CNN features + cluster features:

| Model | What it does |
|---|---|
| **LightGBM** | Gradient boosting — excels at tabular/feature data |
| **Logistic Regression** | Simple linear model — good baseline, fast |
| **Small MLP** | 2-layer neural network — captures non-linear patterns |

Each model outputs class probabilities.

### Layer 4: Fusion Meta-Learner

- **What it does:** Combines all outputs into one final prediction.
- **Input vector per image:**
  ```
  [CNN logits | Cluster features | LightGBM proba | MLP proba]
  ```
- **Model:** Logistic Regression trained on these combined features.
- **Why this works:** The meta-learner learns which model to trust for which type of image.

---

## 📁 Project Structure

```
ML_Research/
│
├── configs/
│   └── config.yaml              ← All settings (change dataset paths here)
│
├── data/                        ← (Optional) Place datasets here
│
├── models/
│   ├── backbone.py              ← CNN feature extractor (EfficientNet/ResNet)
│   ├── clustering.py            ← HDBSCAN clustering pipeline
│   ├── secondary_models.py      ← LightGBM, LogReg, MLP
│   └── fusion.py                ← Meta-learner fusion
│
├── training/
│   ├── train_backbone.py        ← Train the CNN backbone
│   └── train_ensemble.py        ← Train clustering + secondary + fusion
│
├── inference/
│   └── predict.py               ← Full pipeline prediction
│
├── api/
│   └── main.py                  ← FastAPI real-time server
│
├── saved_models/                ← All trained models saved here
│
├── requirements.txt             ← Python dependencies
├── Dockerfile                   ← Docker deployment
├── docker-compose.yaml          ← Docker Compose
└── README.md                    ← You are here
```

---

## 📦 Required Libraries

| Category | Libraries |
|---|---|
| Deep Learning | `torch`, `torchvision`, `timm`, `torchmetrics`, `pytorch-lightning` |
| Clustering | `hdbscan`, `scikit-learn` |
| Boosting | `lightgbm` |
| Config | `pyyaml`, `omegaconf` |
| API | `fastapi`, `uvicorn`, `pydantic`, `python-multipart` |
| Utilities | `numpy`, `pandas`, `Pillow`, `joblib`, `tqdm` |

---

## ⚙️ Installation

### Step 1: Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify installation

```bash
python -c "import torch; import timm; import hdbscan; import lightgbm; print('All good!')"
```

---

## 📂 Dataset Setup

### Where to set your dataset path

Open `configs/config.yaml` and change these three lines:

```yaml
dataset:
  train_path: "PATH_TO_YOUR_TRAIN_FOLDER"     ← Change this
  val_path: "PATH_TO_YOUR_VALIDATION_FOLDER"   ← Change this
  test_path: "PATH_TO_YOUR_TEST_FOLDER"        ← Change this
```

### Required folder format (ImageFolder)

Your dataset must be organized like this:

```
your_dataset/
├── train/
│   ├── class1/
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   ├── class2/
│   │   ├── img001.jpg
│   │   └── ...
│   └── classN/
│       └── ...
├── val/
│   ├── class1/
│   ├── class2/
│   └── classN/
└── test/          ← (Optional)
    ├── class1/
    ├── class2/
    └── classN/
```

**Important:**
- Folder names = class names.
- Each class folder contains only images (JPEG, PNG, etc.).
- Recommended split: 70% train / 15% val / 15% test.
- If you don't have a test set, leave the `test_path` empty — the system will skip test evaluation.

---

## 🚀 Training — Step by Step

Training happens in **two stages**:

### Stage 1: Train the CNN Backbone

```bash
python -m training.train_backbone --config configs/config.yaml
```

**What happens:**
1. Loads your training and validation images.
2. Fine-tunes EfficientNet-B0 (or ResNet18) on your data.
3. Uses early stopping (stops if validation loss doesn't improve for 7 epochs).
4. Saves the best model checkpoint to `saved_models/`.
5. Exports a TorchScript version of the backbone.

**Expected output:**
```
INFO | Classes (5): ['class1', 'class2', 'class3', 'class4', 'class5']
INFO | Train samples: 5000  |  Val samples: 1000
INFO | Starting backbone training …
...
INFO | Best checkpoint: saved_models/backbone-epoch=XX-val_acc=0.XXXX.ckpt
INFO | State dict saved → saved_models/backbone_best.pth
INFO | TorchScript backbone saved → saved_models/backbone_scripted.pt
```

### Stage 2: Train the Ensemble

```bash
python -m training.train_ensemble --config configs/config.yaml
```

**What happens:**
1. Loads the trained backbone (from Stage 1).
2. Extracts feature embeddings from all images.
3. Runs HDBSCAN clustering on the features.
4. Trains LightGBM on features + cluster info.
5. Trains Logistic Regression on features + cluster info.
6. Trains a small MLP on features + cluster info.
7. Combines all outputs and trains the fusion meta-learner.
8. Evaluates on validation (and test if available).
9. Saves everything to `saved_models/`.

**Expected output:**
```
INFO | ═══ Step 1: Feature extraction ═══
INFO | ═══ Step 2: Clustering (HDBSCAN) ═══
INFO | Found 8 clusters, 42 noise points
INFO | ═══ Step 4a: LightGBM ═══
INFO | LightGBM val accuracy: 0.9120
INFO | ═══ Step 4b: Logistic Regression ═══
INFO | LogisticRegression val accuracy: 0.8950
INFO | ═══ Step 4c: Small MLP ═══
INFO | MLP val accuracy: 0.8980
INFO | ═══ Step 5: Fusion meta-learner ═══
INFO | ═══ FUSION Validation Accuracy: 0.9340 ═══
INFO | ═══ Ensemble training complete! ═══
```

### Saved files after training

```
saved_models/
├── backbone_best.pth            ← CNN weights
├── backbone_scripted.pt         ← TorchScript export
├── clustering_pipeline.joblib   ← Scaler + PCA + HDBSCAN
├── lightgbm.joblib              ← LightGBM model
├── logistic_regression.joblib   ← Logistic Regression
├── mlp.ckpt                     ← MLP checkpoint
├── fusion_model.joblib          ← Fusion meta-learner
├── class_names.yaml             ← List of class names
└── ensemble_meta.yaml           ← Model metadata
```

---

## 🧪 Testing the Model

### Run prediction on a single image (CLI)

```bash
python -m inference.predict --image path/to/your/image.jpg --config configs/config.yaml
```

**Output:**
```json
{
  "predicted_class": "class_name",
  "confidence": 0.9523,
  "all_probabilities": {
    "class1": 0.0102,
    "class2": 0.0045,
    "class3": 0.9523,
    "class4": 0.0289,
    "class5": 0.0041
  }
}
```

### Use in Python code

```python
from inference.predict import HybridPredictor

predictor = HybridPredictor("configs/config.yaml")
result = predictor.predict("path/to/image.jpg")

print(result["predicted_class"])  # e.g., "class3"
print(result["confidence"])       # e.g., 0.9523
```

---

## 🌐 FastAPI Server

### Start the server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Available endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Check if server and models are loaded |
| `/predict` | POST | Upload image → get prediction |
| `/classes` | GET | List all class names |
| `/docs` | GET | Interactive API documentation (Swagger UI) |

### API Documentation

Once the server is running, open your browser:

```
http://localhost:8000/docs
```

This gives you an interactive Swagger UI where you can test predictions directly.

---

## 🔮 Real-Time Prediction

### How it works

1. You send an image file to the `/predict` endpoint.
2. The server runs the full pipeline:
   - CNN extracts features + logits
   - HDBSCAN assigns cluster info
   - LightGBM + MLP generate probabilities
   - Fusion meta-learner makes the final decision
3. You get back a JSON response.

### Example curl command

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -F "file=@path/to/your/image.jpg"
```

### Response format

```json
{
  "predicted_class": "class_name",
  "confidence": 0.95,
  "all_probabilities": {
    "class1": 0.02,
    "class2": 0.01,
    "class3": 0.95,
    "class4": 0.01,
    "class5": 0.01
  }
}
```

### Using Python requests

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("path/to/image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

---

## 📦 Model Export & Deployment

### 1. TorchScript Export

The backbone is automatically exported to TorchScript during training:

```
saved_models/backbone_scripted.pt
```

To load it separately:

```python
import torch
model = torch.jit.load("saved_models/backbone_scripted.pt")
model.eval()
```

### 2. LightGBM Model

Saved with `joblib`:

```python
import joblib
model = joblib.load("saved_models/lightgbm.joblib")
```

### 3. How the API loads models

When the FastAPI server starts, it loads **all models** once into memory:
- Backbone (PyTorch)
- Clustering pipeline (joblib)
- LightGBM (joblib)
- Logistic Regression (joblib)
- MLP (Lightning checkpoint)
- Fusion model (joblib)

All models stay in memory for fast inference.

---

### Deploy on Local Machine

```bash
# 1. Train models (see training section above)
# 2. Start server
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Deploy with Docker

```bash
# Build the image
docker build -t hybrid-classifier .

# Run the container
docker run -p 8000:8000 \
  -v $(pwd)/saved_models:/app/saved_models \
  -v $(pwd)/configs:/app/configs \
  hybrid-classifier
```

Or use Docker Compose:

```bash
docker-compose up -d
```

### Deploy on AWS EC2 (Basic)

1. **Launch an EC2 instance** (recommended: `g4dn.xlarge` for GPU or `t3.xlarge` for CPU).

2. **SSH into the instance:**
   ```bash
   ssh -i your-key.pem ubuntu@your-ec2-ip
   ```

3. **Install Docker:**
   ```bash
   sudo apt update
   sudo apt install docker.io docker-compose -y
   sudo systemctl start docker
   ```

4. **Copy your project:**
   ```bash
   scp -i your-key.pem -r ./ML_Research ubuntu@your-ec2-ip:~/
   ```

5. **Run with Docker:**
   ```bash
   cd ML_Research
   docker-compose up -d
   ```

6. **Open port 8000** in your EC2 Security Group (inbound rules).

7. **Access:**
   ```
   http://your-ec2-ip:8000/docs
   ```

---

## ⚙️ Configuration Reference

All settings are in `configs/config.yaml`. Here are the key options:

| Section | Setting | Default | What it does |
|---|---|---|---|
| `backbone` | `model_name` | `efficientnet_b0` | CNN architecture (`efficientnet_b0` or `resnet18`) |
| `backbone` | `freeze_ratio` | `0.6` | Fraction of backbone layers to freeze |
| `backbone` | `dropout` | `0.4` | Dropout rate in classification head |
| `backbone` | `label_smoothing` | `0.1` | Softens one-hot labels |
| `training` | `batch_size` | `32` | Images per batch |
| `training` | `max_epochs` | `50` | Maximum training epochs |
| `training` | `early_stopping_patience` | `7` | Epochs without improvement before stopping |
| `training` | `precision` | `16` | Mixed precision training (16 or 32) |
| `embedding` | `use_pca` | `true` | Apply PCA to embeddings before clustering |
| `embedding` | `pca_components` | `128` | PCA output dimensions |
| `clustering` | `min_cluster_size` | `15` | HDBSCAN minimum cluster size |
| `secondary.lightgbm` | `n_estimators` | `300` | Number of boosting rounds |
| `secondary.mlp` | `hidden_dim` | `128` | MLP hidden layer size |

---

## 📊 Optimization Notes

This system is specifically designed for **5k–7k image datasets**:

- **Frozen backbone** prevents overfitting on small datasets.
- **Data augmentation** (random crop, flip, rotation, color jitter) increases effective dataset size.
- **Dropout (0.4)** regularizes the classifier.
- **Label smoothing** prevents overconfident predictions.
- **Early stopping** halts training when validation stops improving.
- **Ensemble fusion** combines diverse models for better generalization.
- **Lightweight models** keep training fast and memory-efficient.

---

## 🛠 Troubleshooting

| Issue | Solution |
|---|---|
| `CUDA out of memory` | Reduce `batch_size` in config.yaml |
| `No module named 'models'` | Run from the project root directory |
| `Models not loaded` (API) | Train both stages first |
| `FileNotFoundError` for dataset | Check your paths in config.yaml |
| `HDBSCAN finds 0 clusters` | Reduce `min_cluster_size` in config |

---

## 📄 License

This project is for research and educational purposes.
