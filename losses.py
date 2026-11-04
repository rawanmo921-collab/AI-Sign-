"""Contrastive loss, implemented from scratch.

L = y * D^2 + (1-y) * max(0, margin - D)^2

y=1 (same writer): loss = D^2, pulls embeddings together.
y=0 (different writer / forgery): hinge max(0, margin-D)^2, pushes embeddings
apart only until they clear the margin (no reward for pushing further, which
keeps training stable instead of driving negative pairs to infinite distance).
"""

import torch
import torch.nn as nn


class ContrastiveLoss(nn.Module):
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb_a, emb_b, label):
        distance = torch.nn.functional.pairwise_distance(emb_a, emb_b, p=2)
        positive_term = label * distance.pow(2)
        negative_term = (1 - label) * torch.clamp(self.margin - distance, min=0.0).pow(2)
        loss = positive_term + negative_term
        return loss.mean(), distance
