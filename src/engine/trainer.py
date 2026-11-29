"""Shared training and validation loop for VQA baseline models."""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    """Evaluate ``model`` on ``dataloader`` and return ``(avg_loss, accuracy)``."""
    model.eval()
    correct = 0
    total = 0
    losses: List[float] = []
    with torch.no_grad():
        for image, question, labels in dataloader:
            
            image = image.to(device)
            question = question.to(device)
            labels = labels.to(device)
            outputs = model(image, question)
            loss = criterion(outputs, labels)
            losses.append(loss.item())
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    loss = sum(losses) / len(losses)
    acc = correct / total

    return loss, acc


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: str,
    epochs: int,
) -> Dict[str, List[float]]:
    """Train ``model`` for ``epochs`` and record train/val loss and accuracy."""
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        batch_train_losses: List[float] = []
        correct = 0
        total = 0

        model.train()
        for idx, (images, questions, labels) in enumerate(train_loader):
            
            images = images.to(device)
            questions = questions.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, questions)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            batch_train_losses.append(loss.item())
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = sum(batch_train_losses) / len(batch_train_losses)
        train_acc = correct / total

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"EPOCH {epoch + 1}:\tTrain loss: {train_loss:.4f}\t"
            f"Train Acc: {train_acc:.4f}\t"
            f"Val loss: {val_loss:.4f}\tVal Acc: {val_acc:.4f}"
        )

        scheduler.step()

    return history


def build_training_components(
    model: nn.Module,
    lr: float = 1e-3,
    epochs: int = 50,
    gamma: float = 0.1,
    scheduler_step_ratio: float = 0.8,
) -> Tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.StepLR]:
    """Create CrossEntropyLoss, Adam optimizer, and StepLR scheduler."""
    scheduler_step_size = max(1, int(epochs * scheduler_step_ratio))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=scheduler_step_size,
        gamma=gamma,
    )
    return criterion, optimizer, scheduler
