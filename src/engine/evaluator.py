"""Prediction collection and question-type error analysis utilities."""

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect ground-truth labels and predicted class indices over ``dataloader``."""
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for image, question, labels in dataloader:
            outputs = model(image.to(device), question.to(device))
            y_pred += outputs.argmax(1).cpu().tolist()
            y_true += labels.tolist()
    return np.array(y_true), np.array(y_pred)


def question_type(question: str) -> str:
    """Group questions by their first two words (e.g., 'Is this', 'Are there')."""
    return " ".join(question.split()[:2]).capitalize()


def accuracy_by_question_type(
    test_data: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 6,
) -> Tuple[List[str], List[float], List[int]]:
    """Compute accuracy and sample counts for the ``top_k`` most common question types."""
    first_words = np.array([question_type(s["question"]) for s in test_data])
    top_types = [w for w, _ in Counter(first_words).most_common(top_k)]
    model_acc = [
        float((y_pred[first_words == w] == y_true[first_words == w]).mean())
        for w in top_types
    ]
    counts = [int((first_words == w).sum()) for w in top_types]
    return top_types, model_acc, counts
