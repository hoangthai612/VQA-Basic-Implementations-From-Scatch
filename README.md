# Visual Question Answering (VQA) Baselines

## Introduction

**Visual Question Answering (VQA)** is a multimodal machine learning task that combines **Computer Vision** and **Natural Language Processing**: given an image and a natural-language question about it, the model predicts the correct answer.

This repository provides a clean, modular PyTorch implementation of **two foundational VQA baselines** evaluated on a binary (`yes` / `no`) VQA 2.0 subset built from MS COCO `val2014` images (7,846 train / 1,952 validation / 2,022 test QA pairs across 8,127 resized images).

Both baselines follow the classic three-stage VQA pipeline — **Feature Extraction → Feature Fusion (concatenation) → Classification** — to highlight the impact of learned representations over hand-crafted features:

1. **MLP + TF-IDF Baseline (`MLPBaseline`)**: Flattens raw RGB pixels (`224 × 224 × 3`) and encodes the question with a `1000`-dim TF-IDF vector, concatenates both vectors, and classifies them with a multi-layer perceptron.
2. **CNN + Bi-LSTM Baseline (`VQAModel`)**: Extracts visual features with a pretrained `ResNet18` (`timm`) and sequential text features with a 2-layer bidirectional LSTM (`spaCy` + `torchtext`), concatenates the two representations, and predicts `yes` or `no`.

In addition to training and single-image inference scripts, the project includes exploratory data analysis and error-analysis utilities (learning curves, accuracy breakdown by question type, and sample prediction grids).

---

## Project Structure

```text
vqa-baselines/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── vqa_coco_dataset/
│           ├── vaq2.0.TrainImages.txt      # 7,846 QA pairs
│           ├── vaq2.0.DevImages.txt        # 1,952 QA pairs
│           ├── vaq2.0.TestImages.txt       # 2,022 QA pairs
│           └── val2014-resised/            # 8,127 resized COCO val2014 images
├── src/
│   ├── config.py                           # Paths & hyperparameter dataclasses
│   ├── utils.py                            # Random seed & device helpers
│   ├── data/
│   │   ├── loader.py                       # Annotation parser & label mappings
│   │   ├── transforms.py                   # Train/val image transforms
│   │   ├── text_processing.py              # TF-IDF encoder, spaCy vocab & tokenizer
│   │   └── datasets.py                     # MLPVQADataset, VQADataset & DataLoaders
│   ├── models/
│   │   ├── mlp.py                          # MLPBaseline (flattened pixels + TF-IDF)
│   │   └── cnn_lstm.py                     # VQAModel (ResNet18 + Bi-LSTM)
│   ├── engine/
│   │   ├── trainer.py                      # evaluate, fit & optimizer/scheduler factory
│   │   ├── evaluator.py                    # predict, question_type & per-type accuracy
│   │   └── inference.py                    # Single-sample MLP & CNN+LSTM inference
│   └── visualization/
│       └── plots.py                        # EDA, learning curves, error analysis & inference plots
├── scripts/
│   ├── train_mlp.py                        # CLI trainer for MLP baseline
│   ├── train_cnn_lstm.py                   # CLI trainer for CNN+LSTM baseline
│   └── infer.py                            # CLI single-sample inference
├── notebooks/
│   ├── 01_eda.ipynb                        # Dataset exploration & statistics
│   ├── 02_mlp_baseline.ipynb               # MLP baseline workflow (imports from src/)
│   └── 03_cnn_lstm_baseline.ipynb          # CNN+LSTM baseline workflow (imports from src/)
├── checkpoints/                            # Saved model weights (.pt)
└── outputs/                                # Saved training histories & plots
```

---

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## Dataset Download

The raw dataset (`data/raw/`) is excluded from Git via `.gitignore`. Download and extract `vqa_coco_dataset.zip` into `data/raw/vqa_coco_dataset/` so it matches the paths in `src/config.py`:

### Option 1: Using `gdown`

```bash
pip install gdown
mkdir -p data/raw/vqa_coco_dataset
gdown 1_Im0Yl2yAL5sHXQdBfPoW6pFQMANYySJ -O vqa_coco_dataset.zip
unzip -q vqa_coco_dataset.zip -d data/raw/vqa_coco_dataset
rm vqa_coco_dataset.zip
```

*(On Windows PowerShell, replace `mkdir -p` / `unzip` / `rm` with `New-Item -ItemType Directory -Force data/raw/vqa_coco_dataset`, `Expand-Archive vqa_coco_dataset.zip -DestinationPath data/raw/vqa_coco_dataset`, and `Remove-Item vqa_coco_dataset.zip`.)*

### Option 2: Manual Download (if `gdown` hits a quota limit)

1. Download `vqa_coco_dataset.zip` from the [Google Drive dataset folder](https://drive.google.com/drive/folders/1ESYesEVuy-_PDSMC2IGdocrdiO2AL8Nc).
2. Extract its contents into `data/raw/vqa_coco_dataset/` so the layout looks like:

```text
data/raw/vqa_coco_dataset/
├── vaq2.0.TrainImages.txt
├── vaq2.0.DevImages.txt
├── vaq2.0.TestImages.txt
└── val2014-resised/
```

> **Note:** Check that extracting the archive does not create a nested `vqa_coco_dataset/vqa_coco_dataset/` directory—`vaq2.0.TrainImages.txt` and `val2014-resised/` should sit directly inside `data/raw/vqa_coco_dataset/`. If you store the dataset elsewhere, pass `--data-dir` and `--img-dir` to the scripts in `scripts/` or update `DATA_DIR` in `src/config.py`.

---

## Running Experiments

### Option A: Jupyter Notebooks
Open the notebooks in `notebooks/` in order:
1. `notebooks/01_eda.ipynb`
2. `notebooks/02_mlp_baseline.ipynb`
3. `notebooks/03_cnn_lstm_baseline.ipynb`

All notebooks enable `%autoreload 2`, so edits you make in `src/` are automatically picked up without restarting the kernel.

### Option B: CLI Scripts
```bash
# Train MLP baseline
python scripts/train_mlp.py --epochs 50 --save-checkpoint

# Train CNN+LSTM baseline
python scripts/train_cnn_lstm.py --epochs 50 --save-checkpoint

# Run inference on a single image + question
python scripts/infer.py --model-type cnn_lstm --checkpoint checkpoints/cnn_lstm_baseline.pt --image data/raw/vqa_coco_dataset/val2014-resised/COCO_val2014_000000393225.jpg --question "Is this a creamy soup?"
```
