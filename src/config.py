"""Centralized paths and hyperparameters for the VQA baseline project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "vqa_coco_dataset"
IMG_DIR = DATA_DIR / "val2014-resised"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Annotation files
TRAIN_FILE = DATA_DIR / "vaq2.0.TrainImages.txt"
VAL_FILE = DATA_DIR / "vaq2.0.DevImages.txt"
TEST_FILE = DATA_DIR / "vaq2.0.TestImages.txt"

# ImageNet normalization statistics
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """Shared training hyperparameters across both baselines."""

    seed: int = 59
    img_size: int = 224
    train_batch_size: int = 256
    test_batch_size: int = 32
    lr: float = 1e-3
    epochs: int = 50
    scheduler_gamma: float = 0.1
    scheduler_step_ratio: float = 0.8


@dataclass
class MLPConfig:
    """Model and text-feature hyperparameters for the MLP + TF-IDF baseline."""

    tfidf_dim: int = 1000
    hidden_dim: int = 512
    img_size: int = 224


@dataclass
class CNNLSTMConfig:
    """Model and text-feature hyperparameters for the ResNet18 + Bi-LSTM baseline."""

    img_model_name: str = "resnet18"
    embedding_dim: int = 128
    hidden_size: int = 256
    n_layers: int = 2
    drop_p: float = 0.2
    max_seq_len: int = 20
    vocab_min_freq: int = 2
    spacy_model: str = "en_core_web_sm"
    specials: List[str] = field(
        default_factory=lambda: ["<pad>", "<sos>", "<eos>", "<unk>"]
    )

