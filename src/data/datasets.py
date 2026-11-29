"""PyTorch Dataset classes and DataLoader factory for MLP and CNN+LSTM baselines."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import IMG_DIR
from src.data.text_processing import tokenize


class MLPVQADataset(Dataset):
    """PyTorch Dataset for the MLP baseline (raw image tensor + TF-IDF vector)."""

    def __init__(
        self,
        data: List[Dict[str, str]],
        label2idx: Dict[str, int],
        tfidf_vectorizer,
        transform=None,
        img_dir: Union[str, Path] = IMG_DIR,
    ):
        self.transform = transform
        self.data = data
        self.img_dir = img_dir
        self.label2idx = label2idx
        self.tfidf_vectorizer = tfidf_vectorizer
        
        questions = [sample["question"] for sample in data]
        self.question_features = torch.tensor(
            tfidf_vectorizer.transform(questions).toarray(),
            dtype=torch.float,
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        
        img_path = os.path.join(self.img_dir, self.data[index]['image_path'])
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        question = self.question_features[index]
        
        label = self.label2idx[self.data[index]['answer']]
        label = torch.tensor(label, dtype=torch.long)

        return img, question, label

class VQADataset(Dataset):
    """PyTorch Dataset for the CNN+LSTM baseline (image tensor + token index sequence)."""

    def __init__(
        self,
        data: List[Dict[str, str]],
        label2idx: Dict[str, int],
        vocab,
        eng,
        max_seq_len: int = 20,
        transform=None,
        img_dir: Union[str, Path] = IMG_DIR,
    ):
        self.transform = transform
        self.data = data
        self.vocab = vocab
        self.eng = eng
        self.max_seq_len = max_seq_len
        self.img_dir = img_dir
        self.label2idx = label2idx
        
        self.questions = [
            torch.tensor(tokenize(s["question"], vocab, eng, max_seq_len), dtype=torch.long)
            for s in data
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        
        img_path = os.path.join(self.img_dir,
                                self.data[index]['image_path'])
        
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        question = self.questions[index]
        
        label = self.data[index]['answer']
        label = self.label2idx[label]
        label = torch.tensor(label, dtype = torch.long)
        
        return img, question, label


def create_dataloaders(
    
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    train_batch_size: int = 256,
    test_batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    
    """Create train, validation, and test PyTorch DataLoaders."""
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=test_batch_size,
        shuffle=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
    )
    
    return train_loader, val_loader, test_loader
