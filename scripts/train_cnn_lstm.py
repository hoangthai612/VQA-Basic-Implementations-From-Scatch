"""CLI entry point for training and evaluating the ResNet18 + Bi-LSTM VQA baseline."""

import argparse
import json
import sys
from pathlib import Path

import torch

# Ensure project root is on sys.path when running as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    IMG_DIR,
    OUTPUT_DIR,
    CNNLSTMConfig,
    TrainConfig,
)
from src.data.datasets import VQADataset, create_dataloaders
from src.data.loader import build_label_mappings, load_splits
from src.data.text_processing import build_vocab, load_spacy_tokenizer
from src.data.transforms import get_data_transforms
from src.engine.evaluator import predict
from src.engine.trainer import build_training_components, evaluate, fit
from src.models.cnn_lstm import VQAModel
from src.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    train_cfg = TrainConfig()
    model_cfg = CNNLSTMConfig()
    parser = argparse.ArgumentParser(description="Train the CNN+LSTM VQA baseline.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--img-dir", type=Path, default=IMG_DIR)
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs)
    parser.add_argument("--lr", type=float, default=train_cfg.lr)
    parser.add_argument("--train-batch-size", type=int, default=train_cfg.train_batch_size)
    parser.add_argument("--test-batch-size", type=int, default=train_cfg.test_batch_size)
    parser.add_argument("--img-model-name", type=str, default=model_cfg.img_model_name)
    parser.add_argument("--embedding-dim", type=int, default=model_cfg.embedding_dim)
    parser.add_argument("--hidden-size", type=int, default=model_cfg.hidden_size)
    parser.add_argument("--n-layers", type=int, default=model_cfg.n_layers)
    parser.add_argument("--drop-p", type=float, default=model_cfg.drop_p)
    parser.add_argument("--max-seq-len", type=int, default=model_cfg.max_seq_len)
    parser.add_argument("--seed", type=int, default=train_cfg.seed)
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print("Device:", device)

    train_data, val_data, test_data = load_splits(args.data_dir)
    print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    classes, label2idx, idx2label = build_label_mappings(train_data)
    eng = load_spacy_tokenizer()
    vocab = build_vocab(train_data, eng)
    print("Vocabulary size:", len(vocab))

    data_transform = get_data_transforms()
    train_dataset = VQADataset(
        train_data, label2idx=label2idx, vocab=vocab, eng=eng,
        max_seq_len=args.max_seq_len, transform=data_transform["train"], img_dir=args.img_dir,
    )
    val_dataset = VQADataset(
        val_data, label2idx=label2idx, vocab=vocab, eng=eng,
        max_seq_len=args.max_seq_len, transform=data_transform["val"], img_dir=args.img_dir,
    )
    test_dataset = VQADataset(
        test_data, label2idx=label2idx, vocab=vocab, eng=eng,
        max_seq_len=args.max_seq_len, transform=data_transform["val"], img_dir=args.img_dir,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
    )

    model = VQAModel(
        n_classes=len(classes),
        img_model_name=args.img_model_name,
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers,
        hidden_size=args.hidden_size,
        drop_p=args.drop_p,
    ).to(device)

    criterion, optimizer, scheduler = build_training_components(
        model, lr=args.lr, epochs=args.epochs
    )
    history = fit(
        model, train_loader, val_loader,
        criterion, optimizer, scheduler, device, args.epochs,
    )

    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print("Evaluation on val/test dataset")
    print(f"Val accuracy:  {val_acc:.4f} (loss: {val_loss:.4f})")
    print(f"Test accuracy: {test_acc:.4f} (loss: {test_loss:.4f})")

    y_true, y_pred = predict(model, test_loader, device)
    print(f"Test accuracy (predict): {(y_true == y_pred).mean():.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "cnn_lstm_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if args.save_checkpoint:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT_DIR / "cnn_lstm_baseline.pt")
        print(f"Saved checkpoint to {CHECKPOINT_DIR / 'cnn_lstm_baseline.pt'}")


if __name__ == "__main__":
    main()
