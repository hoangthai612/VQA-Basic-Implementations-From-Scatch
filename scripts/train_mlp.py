"""CLI entry point for training and evaluating the MLP + TF-IDF VQA baseline."""

import argparse
import json
import sys
from pathlib import Path

import torch

# Ensure project root is on sys.path when running as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINT_DIR, DATA_DIR, IMG_DIR, OUTPUT_DIR, MLPConfig, TrainConfig
from src.data.datasets import MLPVQADataset, create_dataloaders
from src.data.loader import build_label_mappings, load_splits
from src.data.text_processing import build_tfidf_vectorizer
from src.data.transforms import get_data_transforms
from src.engine.evaluator import predict
from src.engine.trainer import build_training_components, evaluate, fit
from src.models.mlp import MLPBaseline
from src.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    
    train_cfg = TrainConfig()
    mlp_cfg = MLPConfig()
    
    parser = argparse.ArgumentParser(description="Train the MLP + TF-IDF VQA baseline.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--img-dir", type=Path, default=IMG_DIR)
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs)
    parser.add_argument("--lr", type=float, default=train_cfg.lr)
    parser.add_argument("--train-batch-size", type=int, default=train_cfg.train_batch_size)
    parser.add_argument("--test-batch-size", type=int, default=train_cfg.test_batch_size)
    parser.add_argument("--tfidf-dim", type=int, default=mlp_cfg.tfidf_dim)
    parser.add_argument("--hidden-dim", type=int, default=mlp_cfg.hidden_dim)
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
    data_transform = get_data_transforms()
    tfidf_vectorizer = build_tfidf_vectorizer(train_data, max_features=args.tfidf_dim)

    # All splits use data_transform['val'] so flattened pixel vectors have a fixed size
    mlp_train_dataset = MLPVQADataset(
        train_data, label2idx, tfidf_vectorizer,
        transform=data_transform["val"], img_dir=args.img_dir,
    )
    mlp_val_dataset = MLPVQADataset(
        val_data, label2idx, tfidf_vectorizer,
        transform=data_transform["val"], img_dir=args.img_dir,
    )
    mlp_test_dataset = MLPVQADataset(
        test_data, label2idx, tfidf_vectorizer,
        transform=data_transform["val"], img_dir=args.img_dir,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        mlp_train_dataset,
        mlp_val_dataset,
        mlp_test_dataset,
        train_batch_size=args.train_batch_size,
        test_batch_size=args.test_batch_size,
    )

    model = MLPBaseline(
        num_classes=len(classes),
        img_size=224,
        tfidf_dim=args.tfidf_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {n_params:,}")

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
    with open(OUTPUT_DIR / "mlp_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if args.save_checkpoint:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT_DIR / "mlp_baseline.pt")
        print(f"Saved checkpoint to {CHECKPOINT_DIR / 'mlp_baseline.pt'}")


if __name__ == "__main__":
    main()
