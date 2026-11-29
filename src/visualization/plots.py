"""Reusable visualization functions extracted from the VQA notebooks."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.engine.evaluator import accuracy_by_question_type


def plot_sample_images(
    data: Sequence[Dict[str, str]],
    img_dir: Union[str, Path],
    num_samples: int = 4,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Display a row of sample images with their questions and ground-truth answers."""
    fig, axes = plt.subplots(1, num_samples, figsize=(4 * num_samples, 5))
    if num_samples == 1:
        axes = [axes]
    for ax, sample in zip(axes, data[:num_samples]):
        img = Image.open(os.path.join(img_dir, sample["image_path"]))
        ax.imshow(img)
        ax.set_title(
            f"{sample['question']}\nAnswer: {sample['answer']}", fontsize=9
        )
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_dataset_statistics(
    train_data: Sequence[Dict[str, str]],
    val_data: Sequence[Dict[str, str]],
    test_data: Sequence[Dict[str, str]],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot yes/no class ratios per split and question length histogram for train."""
    splits = {"Train": train_data, "Val": val_data, "Test": test_data}

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))

    # Share of 'yes' / 'no' answers in each split
    names = list(splits)
    yes_ratio = [
        np.mean([s["answer"] == "yes" for s in d]) for d in splits.values()
    ]
    no_ratio = [1 - r for r in yes_ratio]
    ax[0].bar(names, no_ratio, label="no", color="tab:red")
    ax[0].bar(names, yes_ratio, bottom=no_ratio, label="yes", color="tab:green")
    for i, (n, y) in enumerate(zip(no_ratio, yes_ratio)):
        ax[0].text(i, n / 2, f"{n:.1%}", ha="center", color="white")
        ax[0].text(i, n + y / 2, f"{y:.1%}", ha="center", color="white")
    ax[0].set_title("Answer distribution per split")
    ax[0].set_ylabel("Ratio")
    ax[0].set_ylim(0, 1.15)
    ax[0].legend(ncol=2, loc="upper center")

    # Question length in words (the '?' at the end is not counted)
    lengths = [len(s["question"].replace("?", "").split()) for s in train_data]
    ax[1].hist(
        lengths,
        bins=np.arange(min(lengths), max(lengths) + 2) - 0.5,
        color="tab:blue",
        edgecolor="white",
    )
    ax[1].set_title("Question length (train)")
    ax[1].set_xlabel("Number of words")
    ax[1].set_ylabel("Number of questions")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()

    for name, d in splits.items():
        n_yes = sum(s["answer"] == "yes" for s in d)
        print(f"{name}: {len(d)} samples ({n_yes} yes, {len(d) - n_yes} no)")


def plot_learning_curves(
    history: Dict[str, List[float]],
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot training and validation loss and accuracy curves across epochs."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs_range = range(1, len(history["train_loss"]) + 1)
    prefix = f"{title_prefix}: " if title_prefix else ""

    ax[0].plot(epochs_range, history["train_loss"], label="Train")
    ax[0].plot(
        epochs_range, history["val_loss"], label="Val", color="tab:orange"
    )
    ax[0].set_title(f"{prefix}Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Cross-entropy loss")
    ax[0].legend()

    ax[1].plot(epochs_range, history["train_acc"], label="Train")
    ax[1].plot(
        epochs_range, history["val_acc"], label="Val", color="tab:orange"
    )
    ax[1].set_title(f"{prefix}Accuracy")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_accuracy_by_question_type(
    test_data: Sequence[Dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    top_k: int = 6,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot test accuracy grouped by the first two words of each question."""
    top_types, model_acc, counts = accuracy_by_question_type(
        test_data, y_true, y_pred, top_k=top_k
    )

    x = np.arange(len(top_types))
    plt.figure(figsize=(9, 4))
    bars = plt.bar(x, model_acc, width=0.5, color="tab:blue")
    plt.bar_label(bars, labels=[f"{a:.1%}" for a in model_acc])
    plt.xticks(x, [f"{w}\n(n={c})" for w, c in zip(top_types, counts)])
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.title(f"{model_name}: test accuracy by question type (first two words)")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_sample_predictions(
    test_data: Sequence[Dict[str, str]],
    y_pred: np.ndarray,
    idx2label: Dict[int, str],
    img_dir: Union[str, Path],
    seed: int = 59,
    num_samples: int = 8,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Show a grid of random test predictions (green = correct, red = wrong)."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(test_data), size=num_samples, replace=False)

    nrows = 2
    ncols = (num_samples + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    for ax, i in zip(axes.flat, ids):
        sample = test_data[i]
        pred = idx2label[int(y_pred[i])]
        color = "green" if pred == sample["answer"] else "red"
        ax.imshow(Image.open(os.path.join(img_dir, sample["image_path"])))
        ax.set_title(
            f"{sample['question']}\nLabel: {sample['answer']} | Pred: {pred}",
            fontsize=9,
            color=color,
        )
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_single_inference(
    img_path: Union[str, Path],
    question: str,
    label: Optional[str],
    prediction: Optional[str],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Display an image with its question, optional true label, and prediction."""
    plt.imshow(Image.open(img_path).convert("RGB"))
    plt.xticks([])
    plt.yticks([])
    lines = [f"Question: {question}"]
    if label is not None:
        lines.append(f"Label: {label}")
    lines.append(f"Prediction: {prediction}")
    plt.xlabel("\n".join(lines), loc="left", family="monospace")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
