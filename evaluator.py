"""Evaluation utilities: distances/similarities, classification metrics, ROC/AUC, t-SNE."""

import json
import os

import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_curve, auc, confusion_matrix)

from src.utils import SEED


@torch.no_grad()
def collect_embeddings_and_distances(model, loader, device):
    model.eval()
    all_dist, all_cos, all_labels = [], [], []
    all_emb_a, all_emb_b = [], []
    for img_a, img_b, label in loader:
        img_a, img_b = img_a.to(device), img_b.to(device)
        emb_a, emb_b = model(img_a, img_b)
        dist = torch.nn.functional.pairwise_distance(emb_a, emb_b, p=2)
        cos = torch.nn.functional.cosine_similarity(emb_a, emb_b)
        all_dist.append(dist.cpu().numpy())
        all_cos.append(cos.cpu().numpy())
        all_labels.append(label.numpy())
        all_emb_a.append(emb_a.cpu().numpy())
        all_emb_b.append(emb_b.cpu().numpy())
    return (np.concatenate(all_dist), np.concatenate(all_cos), np.concatenate(all_labels),
            np.concatenate(all_emb_a), np.concatenate(all_emb_b))


def compute_metrics(distances, labels, threshold):
    preds = (distances < threshold).astype(int)
    labels = np.asarray(labels).astype(int)  # loader yields float labels; sklearn wants discrete
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "confusion_matrix": cm.tolist(),
    }


def compute_roc_auc(distances, labels):
    # smaller distance = more likely genuine, so use -distance as the "score"
    fpr, tpr, thresholds = roc_curve(labels, -distances)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


def compute_tsne(embeddings, n_components=2, seed=SEED, perplexity=30):
    # sklearn requires perplexity < n_samples; clamp so small eval sets don't crash.
    perplexity = max(5.0, min(float(perplexity), (len(embeddings) - 1) / 3.0))
    tsne = TSNE(n_components=n_components, random_state=seed, perplexity=perplexity, init="pca")
    return tsne.fit_transform(embeddings)


def save_metrics(metrics: dict, path: str, extra: dict = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(metrics)
    if extra:
        payload.update(extra)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
