"""Preprocessing pipelines for signature images.

Grayscale -> 3-channel (to reuse ImageNet-pretrained ResNet18) -> resize to 224x224
-> (train only) mild affine augmentation simulating natural signing variation
-> tensor -> ImageNet normalization.
"""

from torchvision import transforms

from src.utils import IMG_SIZE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(img_size: int = IMG_SIZE):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=5, translate=(0.02, 0.02)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transform(img_size: int = IMG_SIZE):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
