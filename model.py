"""Siamese encoder: shared-weight ResNet18 backbone -> L2-normalized embedding.

Embeddings (metric learning) generalize to writers never seen during training,
unlike a fixed-class classifier which would need retraining for every new writer.
"""

import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from src.utils import EMBEDDING_DIM


class SiameseEncoder(nn.Module):
    """Shared-weight encoder: image -> L2-normalized embedding on the unit hypersphere."""

    def __init__(self, embedding_dim: int = EMBEDDING_DIM, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()  # remove classifier, keep 512-d pooled features
        self.backbone = backbone
        self.projection = nn.Linear(512, embedding_dim)

    def forward_once(self, x):
        features = self.backbone(x)             # (B, 512)
        embedding = self.projection(features)   # (B, embedding_dim)
        embedding = F.normalize(embedding, p=2, dim=1)  # unit hypersphere
        return embedding

    def forward(self, img_a, img_b):
        emb_a = self.forward_once(img_a)
        emb_b = self.forward_once(img_b)  # SAME weights reused -> "Siamese"
        return emb_a, emb_b
