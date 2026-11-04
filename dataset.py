"""CEDAR metadata loading, writer-level splitting, and pair-generation Dataset."""

import glob
import os
import random

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.utils import SEED


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def locate_cedar_dirs(raw_dir: str):
    """CEDAR mirrors sometimes nest folders differently — search for them.

    Picks the candidate holding the most images (some archives ship an empty
    placeholder alongside the real folder) and fails with an actionable message
    rather than a bare assert, which would vanish under `python -O`.
    """
    def best(name):
        candidates = glob.glob(os.path.join(raw_dir, "**", name), recursive=True)
        candidates = [c for c in candidates if os.path.isdir(c)]
        if not candidates:
            return None
        return max(candidates, key=lambda d: len(list_images(d)))

    org_dir, forg_dir = best("full_org"), best("full_forg")
    missing = [n for n, d in (("full_org", org_dir), ("full_forg", forg_dir)) if d is None]
    if missing:
        raise FileNotFoundError(
            f"Could not locate {' and '.join(missing)} under {raw_dir!r}.\n"
            "Expected layout:  data/raw/full_org/  (genuine)  and  data/raw/full_forg/  (forged).\n"
            "Run `python main.py prepare --source <path-or-url>` to install the CEDAR dataset."
        )
    return org_dir, forg_dir


def list_images(directory: str):
    """Sorted image filenames in a directory — sorted so metadata order is deterministic."""
    if not os.path.isdir(directory):
        return []
    return sorted(f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTS))


def build_metadata(org_dir: str, forg_dir: str) -> pd.DataFrame:
    """Parse CEDAR filenames (original_{writer}_{sample}.png / forgeries_{writer}_{sample}.png)."""
    records = []
    for directory, label in ((org_dir, "genuine"), (forg_dir, "forged")):
        for fname in list_images(directory):
            parts = os.path.splitext(fname)[0].split("_")
            writer = parts[1] if len(parts) > 1 else "unknown"
            records.append({"filepath": os.path.join(directory, fname), "writer": writer, "label": label})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No images found in {org_dir!r} or {forg_dir!r}.")
    return df


def sort_writers(writers):
    """Numeric-aware sort so writer '10' follows '9' instead of '1' (stable splits)."""
    return sorted(writers, key=lambda w: (0, int(w)) if str(w).isdigit() else (1, str(w)))


def split_by_writer(meta_df: pd.DataFrame, seed: int = SEED):
    """Split by writer ID (not by image) so no writer's handwriting leaks across splits."""
    writers = sort_writers(meta_df["writer"].unique())
    train_writers, temp_writers = train_test_split(writers, test_size=0.3, random_state=seed)
    val_writers, test_writers = train_test_split(temp_writers, test_size=0.5, random_state=seed)

    train_df = meta_df[meta_df.writer.isin(train_writers)].reset_index(drop=True)
    val_df = meta_df[meta_df.writer.isin(val_writers)].reset_index(drop=True)
    test_df = meta_df[meta_df.writer.isin(test_writers)].reset_index(drop=True)
    return train_df, val_df, test_df


class SignaturePairDataset(Dataset):
    """Generates (image_A, image_B, label) signature pairs on the fly.

    label = 1  -> positive pair (two genuine signatures, same writer)
    label = 0  -> negative pair (genuine vs forged of the same writer,
                  or genuine vs genuine of a different writer)
    """

    def __init__(self, df: pd.DataFrame, transform=None, pairs_per_epoch: int = 4000,
                 neg_cross_writer_ratio: float = 0.3, seed: int = SEED):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.pairs_per_epoch = pairs_per_epoch
        self.neg_cross_writer_ratio = neg_cross_writer_ratio
        self.seed = seed

        writers = sort_writers(self.df["writer"].unique())
        self.by_writer_genuine = {
            w: self.df[(self.df.writer == w) & (self.df.label == "genuine")]["filepath"].tolist()
            for w in writers
        }
        self.by_writer_forged = {
            w: self.df[(self.df.writer == w) & (self.df.label == "forged")]["filepath"].tolist()
            for w in writers
        }
        self.writers = [
            w for w in writers
            if len(self.by_writer_genuine.get(w, [])) >= 2 and len(self.by_writer_forged.get(w, [])) >= 1
        ]
        if not self.writers:
            raise ValueError(
                "No usable writers in this split: each writer needs >=2 genuine and >=1 forged "
                f"signature to form pairs (saw {len(writers)} writers, "
                f"{(self.df.label == 'genuine').sum()} genuine / {(self.df.label == 'forged').sum()} forged images)."
            )

    def __len__(self):
        return self.pairs_per_epoch

    def _load(self, path):
        img = Image.open(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img

    def _rng_for(self, idx: int) -> random.Random:
        """Per-index RNG, so sampling depends only on (seed, idx).

        A single shared self.rng breaks under DataLoader(num_workers>0): every worker
        process inherits an identical copy of its state, so the workers hand back the
        *same* pairs instead of complementary ones — silently shrinking the effective
        dataset. Deriving the stream from idx also makes each epoch reproducible.
        """
        return random.Random((self.seed * 1_000_003 + idx) & 0xFFFFFFFF)

    def _positive_pair(self, rng: random.Random):
        w = rng.choice(self.writers)
        a, b = rng.sample(self.by_writer_genuine[w], 2)
        return a, b, 1

    def _negative_pair(self, rng: random.Random):
        if rng.random() < self.neg_cross_writer_ratio and len(self.writers) > 1:
            w1, w2 = rng.sample(self.writers, 2)
            a = rng.choice(self.by_writer_genuine[w1])
            b = rng.choice(self.by_writer_genuine[w2])
        else:
            w = rng.choice(self.writers)
            a = rng.choice(self.by_writer_genuine[w])
            b = rng.choice(self.by_writer_forged[w])
        return a, b, 0

    def __getitem__(self, idx):
        rng = self._rng_for(idx)
        if idx % 2 == 0:
            path_a, path_b, label = self._positive_pair(rng)
        else:
            path_a, path_b, label = self._negative_pair(rng)
        img_a = self._load(path_a)
        img_b = self._load(path_b)
        return img_a, img_b, float(label)
