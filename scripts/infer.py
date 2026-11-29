"""CLI entry point for single-sample VQA inference."""

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CNNLSTMConfig, DATA_DIR, MLPConfig
from src.data.loader import build_label_mappings, load_splits
from src.data.text_processing import (
    build_tfidf_vectorizer,
    build_vocab,
    load_spacy_tokenizer,
)
from src.data.transforms import get_data_transforms
from src.engine.inference import cnn_lstm_inference, mlp_inference
from src.models.mlp import MLPBaseline
from src.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-sample VQA inference.")
    parser.add_argument(
        "--model-type",
        choices=["mlp", "cnn_lstm"],
        required=True,
        help="Which baseline model to run.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt weights.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--question", type=str, required=True, help="Question about the image.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    train_data, _, _ = load_splits(args.data_dir)
    classes, _, idx2label = build_label_mappings(train_data)
    val_transform = get_data_transforms()["val"]

    if args.model_type == "mlp":
        cfg = MLPConfig()
        tfidf_vectorizer = build_tfidf_vectorizer(train_data, max_features=cfg.tfidf_dim)
        model = MLPBaseline(
            num_classes=len(classes),
            img_size=cfg.img_size,
            tfidf_dim=cfg.tfidf_dim,
            hidden_dim=cfg.hidden_dim,
        ).to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        prediction = mlp_inference(
            args.image, args.question, model, tfidf_vectorizer, val_transform, idx2label, device
        )
    else:
        from src.models.cnn_lstm import VQAModel

        cfg = CNNLSTMConfig()
        eng = load_spacy_tokenizer(cfg.spacy_model)
        vocab = build_vocab(train_data, eng, min_freq=cfg.vocab_min_freq, specials=cfg.specials)
        model = VQAModel(
            n_classes=len(classes),
            img_model_name=cfg.img_model_name,
            vocab_size=len(vocab),
            embedding_dim=cfg.embedding_dim,
            n_layers=cfg.n_layers,
            hidden_size=cfg.hidden_size,
            drop_p=cfg.drop_p,
        ).to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        prediction = cnn_lstm_inference(
            args.image,
            args.question,
            model,
            vocab,
            eng,
            val_transform,
            idx2label,
            device,
            max_seq_len=cfg.max_seq_len,
        )

    print(f"Image:      {args.image}")
    print(f"Question:   {args.question}")
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
