"""CNN (ResNet18) + Bi-LSTM baseline model for Visual Question Answering."""

import timm
import torch
import torch.nn as nn


class VQAModel(nn.Module):
    """Pretrained CNN image encoder + Bi-LSTM question encoder with late fusion."""

    def __init__(
        self,
        n_classes: int,
        img_model_name: str,
        vocab_size: int,
        embedding_dim: int,
        n_layers: int = 2,
        hidden_size: int = 256,
        drop_p: float = 0.2,
    ):
        super(VQAModel, self).__init__()
        
        self.image_encoder = timm.create_model(
            img_model_name,
            pretrained = True,
            num_classes = hidden_size
        )
        
        for param in self.image_encoder.parameters():
            param.requires_grad = True
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm1 = nn.LSTM(
            input_size = embedding_dim,
            hidden_size = hidden_size,
            num_layers = n_layers,
            batch_first = True,
            bidirectional = True,
            dropout = drop_p
        )
        
        self.fc1 = nn.Linear(hidden_size*3, hidden_size)
        self.dropout = nn.Dropout(drop_p)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, n_classes)

    def forward(self, img: torch.Tensor, text: torch.Tensor):
        
        img_features = self.image_encoder(img)
        
        text_emb = self.embedding(text)
        
        lstm_out, _ = self.lstm1(text_emb)
        
        lstm_out = lstm_out[:,-1,:]
        
        combined = torch.cat((img_features, lstm_out), dim = 1)
        
        x = self.fc1(combined)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
