"""MLP + TF-IDF baseline model for Visual Question Answering."""

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Flattened raw-pixel image + TF-IDF question concatenated into an MLP."""

    def __init__(
        self,
        num_classes: int,
        img_size: int,
        tfidf_dim: int,
        hidden_dim: int = 512,
    ):
        super().__init__()
        
        self.img_flatten_dim = 3 * img_size * img_size

        # Bottleneck : Fusion Layer
        fusion_dim = self.img_flatten_dim + tfidf_dim
        
        self.bottleneck = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        
        # Fully connected (FC): Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim//2, num_classes)
        )

    def forward(self, images: torch.Tensor, text_features: torch.Tensor):
        
        batch_size = images.size(0)
        
        # Feature extraction : flatten image
        img_features = images.view(batch_size, -1)
        
        # Fusion : concatenate image and text features
        combined = torch.cat([img_features, text_features], dim = 1)
        fused_features = self.bottleneck(combined)
        
        # Classifier
        output = self.classifier(fused_features)
        
        return output
    
