"""Single-pair inference and Grad-CAM explainability for the Siamese encoder."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def colorize_cam(cam, base_image, alpha: float = 0.4) -> Image.Image:
    """Blend a [0,1] Grad-CAM heat-map over a grayscale signature.

    The 'jet' ramp is implemented directly in numpy so the deployable apps need only
    numpy + Pillow — matplotlib is a heavy dependency to ship to a Space just to
    colour-map one array.
    """
    x = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    r = np.clip(np.minimum(4 * x - 1.5, -4 * x + 4.5), 0, 1)
    g = np.clip(np.minimum(4 * x - 0.5, -4 * x + 3.5), 0, 1)
    b = np.clip(np.minimum(4 * x + 0.5, -4 * x + 2.5), 0, 1)
    heat = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    base = np.array(base_image.convert("L").resize((x.shape[1], x.shape[0])))
    base = np.stack([base] * 3, axis=-1)
    return Image.fromarray(((1 - alpha) * base + alpha * heat).astype(np.uint8))


def predict_pair(model, img_path_a, img_path_b, transform, device, threshold=0.5):
    """Returns prediction, similarity score, cosine similarity, distance, and confidence."""
    model.eval()
    img_a = transform(Image.open(img_path_a).convert("L")).unsqueeze(0).to(device)
    img_b = transform(Image.open(img_path_b).convert("L")).unsqueeze(0).to(device)

    with torch.no_grad():
        emb_a, emb_b = model(img_a, img_b)
        distance = F.pairwise_distance(emb_a, emb_b, p=2).item()
        cosine_sim = F.cosine_similarity(emb_a, emb_b).item()

    similarity_score = max(0.0, 1.0 - distance / 2.0)  # heuristic normalization to [0,1]
    is_genuine = distance < threshold
    confidence = min(1.0, abs(distance - threshold) / threshold)

    return {
        "prediction": "Genuine Match" if is_genuine else "Forged / Non-match",
        "similarity_score": round(similarity_score * 100, 2),
        "cosine_similarity": round(cosine_sim, 4),
        "euclidean_distance": round(distance, 4),
        "confidence": round(confidence * 100, 2),
    }


def predict_pair_images(model, image_a: Image.Image, image_b: Image.Image, transform, device, threshold=0.5):
    """Same as predict_pair but takes already-loaded PIL images (used by the Gradio app)."""
    model.eval()
    tensor_a = transform(image_a.convert("L")).unsqueeze(0).to(device)
    tensor_b = transform(image_b.convert("L")).unsqueeze(0).to(device)

    with torch.no_grad():
        emb_a, emb_b = model(tensor_a, tensor_b)
        distance = F.pairwise_distance(emb_a, emb_b, p=2).item()
        cosine_sim = F.cosine_similarity(emb_a, emb_b).item()

    similarity_score = max(0.0, 1.0 - distance / 2.0)
    is_genuine = distance < threshold
    confidence = min(1.0, abs(distance - threshold) / threshold)

    return {
        "prediction": "Genuine Match" if is_genuine else "Forged / Non-match",
        "similarity_score": round(similarity_score * 100, 2),
        "cosine_similarity": round(cosine_sim, 4),
        "euclidean_distance": round(distance, 4),
        "confidence": round(confidence * 100, 2),
    }


class SiameseGradCAM:
    """Grad-CAM adapted for a Siamese encoder.

    Backpropagates a scalar score through the last convolutional block (layer4) and
    weights the activations by their gradients.

    Choosing that score matters here: `forward_once` L2-normalizes its output, so the
    embedding's squared norm is identically 1.0 for *every* input. Differentiating a
    constant yields an all-zero gradient and therefore a blank heatmap. Instead we use
    either the similarity to a reference signature (the pair-aware explanation the UI
    actually wants) or, with no reference, the pre-normalization projection.
    """

    def __init__(self, model, target_layer=None):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer = target_layer or model.backbone.layer4[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, img_tensor, reference_tensor=None):
        """Heat-map for img_tensor.

        reference_tensor: the other signature in the pair. When given, the CAM highlights
        the regions driving the match/non-match decision against that signature; when
        omitted it highlights whatever the encoder responds to most strongly overall.
        """
        self.model.zero_grad()

        if reference_tensor is not None:
            with torch.no_grad():
                reference = self.model.forward_once(reference_tensor)
            embedding = self.model.forward_once(img_tensor)
            score = (embedding * reference).sum()  # cosine sim: both are unit vectors
        else:
            # Pre-normalization projection — unlike forward_once's output, this varies
            # with the input, so it has a non-zero gradient.
            score = self.model.projection(self.model.backbone(img_tensor)).pow(2).sum()

        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=img_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
