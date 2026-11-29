"""Single-sample inference functions for the MLP and CNN+LSTM baselines."""

from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
from PIL import Image

from src.data.text_processing import tokenize


def mlp_inference(
    img_path: Union[str, Path],
    question: str,
    model: nn.Module,
    tfidf_vectorizer,
    transform,
    idx2label: Dict[int, str],
    device: str,
) -> Optional[str]:
    
    """Predict an answer string for a single ``(image, question)`` pair using MLP."""
    
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)
    
    question = tfidf_vectorizer.transform([question])
    question = torch.tensor(question.toarray(), dtype = torch.float)
    question = question.to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(img, question)
        _, predicted = torch.max(output, 1)
    
    return idx2label[predicted.item()]


def cnn_lstm_inference(
    img_path: Union[str, Path],
    question: str,
    model: nn.Module,
    vocab,
    eng,
    transform,
    idx2label: Dict[int, str],
    device: str,
    max_seq_len: int = 20,
) -> Optional[str]:
    """Predict an answer string for a single ``(image, question)`` pair using CNN+LSTM."""
    
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)
    
    question = tokenize(question, vocab, eng, max_seq_len)
    question = torch.tensor(question, dtype = torch.long)
    question = question.unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(img, question)
        _, predicted = torch.max(output, 1)
        
    return idx2label[predicted.item()]


