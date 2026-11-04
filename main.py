"""DeepSign AI — command-line entry point for the whole pipeline.

The notebooks in notebooks/ are written for Google Colab (they call
`from google.colab import files` and use `!pip` magics), so they cannot run on a
local machine. This module exposes the same pipeline as plain, headless commands:

    python main.py prepare              # locate/install CEDAR, run EDA, write writer-level splits
    python main.py train                # train the Siamese encoder, checkpoint the best epoch
    python main.py evaluate             # metrics + ROC/confusion/t-SNE figures on unseen writers
    python main.py infer A.png B.png    # single-pair verification (+ Grad-CAM overlay)
    python main.py app                  # launch the Gradio UI on localhost
    python main.py all                  # prepare -> train -> evaluate

Everything is resolved relative to the project root, so the commands work from any
working directory.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to outputs/figures, never displayed
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils import (SEED, IMG_SIZE, BATCH_SIZE, DIST_THRESHOLD,  # noqa: E402
                       set_seed, get_device, ensure_project_dirs)


# --------------------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------------------

def _extract_archive(archive: str, dest: str) -> None:
    """Extract .zip natively; shell out to 7-Zip/WinRAR for .rar (CEDAR ships as .rar)."""
    lower = archive.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        return

    if lower.endswith(".rar"):
        extractors = [
            (r"C:\Program Files\7-Zip\7z.exe", ["x", "-y", archive, f"-o{dest}"]),
            (r"C:\Program Files\WinRAR\UnRAR.exe", ["x", "-y", archive, dest + os.sep]),
            (shutil.which("7z") or "", ["x", "-y", archive, f"-o{dest}"]),
            (shutil.which("unrar") or "", ["x", "-y", archive, dest + os.sep]),
        ]
        for exe, args in extractors:
            if exe and os.path.exists(exe):
                subprocess.run([exe] + args, check=True, stdout=subprocess.DEVNULL)
                return
        raise RuntimeError(
            f"Cannot extract {archive!r}: no RAR extractor found. Install 7-Zip, or extract "
            "the archive by hand so that full_org/ and full_forg/ land in data/raw/."
        )

    raise RuntimeError(f"Unsupported archive type: {archive!r} (expected .zip or .rar)")


def _install_dataset(source: str, raw_dir: str) -> None:
    """Install CEDAR into data/raw from a URL, an archive, or an existing folder."""
    from src.dataset import list_images

    tmpdir = tempfile.mkdtemp(prefix="cedar_")
    try:
        if source.startswith(("http://", "https://")):
            import urllib.request
            archive = os.path.join(tmpdir, os.path.basename(source) or "cedar_download")
            print(f"Downloading {source} ...")
            urllib.request.urlretrieve(source, archive)
            print(f"  downloaded {os.path.getsize(archive) / 1e6:.1f} MB")
            staged = os.path.join(tmpdir, "extracted")
            os.makedirs(staged, exist_ok=True)
            _extract_archive(archive, staged)
        elif os.path.isfile(source):
            staged = os.path.join(tmpdir, "extracted")
            os.makedirs(staged, exist_ok=True)
            _extract_archive(source, staged)
        elif os.path.isdir(source):
            staged = source
        else:
            raise FileNotFoundError(f"--source {source!r} is not a URL, file, or directory.")

        # Find full_org/full_forg anywhere in the staged tree and copy them into data/raw.
        found = {}
        for dirpath, dirnames, _ in os.walk(staged):
            for name in ("full_org", "full_forg"):
                if name in dirnames:
                    candidate = os.path.join(dirpath, name)
                    if len(list_images(candidate)) > len(list_images(found.get(name, ""))):
                        found[name] = candidate

        missing = {"full_org", "full_forg"} - set(found)
        if missing:
            raise FileNotFoundError(
                f"{source!r} does not contain {sorted(missing)}. "
                "Expected a CEDAR archive with full_org/ and full_forg/."
            )

        for name, src in found.items():
            dst = os.path.join(raw_dir, name)
            os.makedirs(dst, exist_ok=True)
            n_before = len(list_images(dst))
            for fname in list_images(src):
                target = os.path.join(dst, fname)
                if not os.path.exists(target):
                    shutil.copy2(os.path.join(src, fname), target)
            print(f"  {name}: {n_before} -> {len(list_images(dst))} images")
    finally:
        if os.path.isdir(tmpdir):
            shutil.rmtree(tmpdir, ignore_errors=True)


def _run_eda(meta_df, figures_dir):
    """Reproduce the notebook-01 EDA plots headlessly."""
    from PIL import Image

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    meta_df["label"].value_counts().plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"])
    axes[0].set_title("Genuine vs Forged — Class Distribution")
    axes[0].set_ylabel("Count")
    meta_df.groupby("writer")["label"].count().plot(kind="hist", bins=20, ax=axes[1], color="#55A868")
    axes[1].set_title("Signatures per Writer")
    axes[1].set_xlabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "class_distribution.png"), dpi=150)
    plt.close(fig)

    sample_paths = meta_df["filepath"].sample(min(300, len(meta_df)), random_state=SEED)
    widths, heights = zip(*[Image.open(p).size for p in sample_paths])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(widths, heights, alpha=0.5)
    ax.set_xlabel("Width (px)"); ax.set_ylabel("Height (px)")
    ax.set_title("Sampled Image Dimensions")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "image_dimensions.png"), dpi=150)
    plt.close(fig)
    print(f"  image dims: width {min(widths)}-{max(widths)}, height {min(heights)}-{max(heights)}")

    writers = meta_df["writer"].unique()[:4]
    fig, axes = plt.subplots(len(writers), 2, figsize=(6, 3 * len(writers)))
    for i, w in enumerate(writers):
        for j, lbl in enumerate(("genuine", "forged")):
            subset = meta_df[(meta_df.writer == w) & (meta_df.label == lbl)]
            if len(subset):
                axes[i, j].imshow(Image.open(subset.iloc[0]["filepath"]), cmap="gray")
            axes[i, j].set_title(f"Writer {w} — {lbl.capitalize()}")
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "sample_pairs.png"), dpi=150)
    plt.close(fig)


def cmd_prepare(args):
    """Locate/install CEDAR, run EDA, and write the writer-level train/val/test split."""
    from src.dataset import locate_cedar_dirs, build_metadata, split_by_writer, list_images

    set_seed(SEED)
    paths = ensure_project_dirs(PROJECT_ROOT)
    raw_dir = paths["data_raw"]

    if args.source:
        _install_dataset(args.source, raw_dir)

    org_dir, forg_dir = locate_cedar_dirs(raw_dir)
    print(f"Genuine dir: {org_dir} | {len(list_images(org_dir))} files")
    print(f"Forged dir : {forg_dir} | {len(list_images(forg_dir))} files")

    meta_df = build_metadata(org_dir, forg_dir)
    print(f"Total images: {len(meta_df)} | Unique writers: {meta_df['writer'].nunique()}")
    print(meta_df["label"].value_counts().to_string())

    _run_eda(meta_df, paths["figures"])

    train_df, val_df, test_df = split_by_writer(meta_df, seed=SEED)
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        df.to_csv(os.path.join(paths["data_splits"], f"{name}.csv"), index=False)
        print(f"{name:5s}: {df.writer.nunique():3d} writers, {len(df):5d} images")
    print("Splits saved to", paths["data_splits"])


# --------------------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------------------

def _make_loaders(paths, splits, pairs, num_workers, seeds):
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from src.dataset import SignaturePairDataset
    from src.transforms import get_train_transform, get_eval_transform

    pin = torch.cuda.is_available()  # pin_memory only helps (and only applies) with a GPU
    loaders = []
    for split, n_pairs, seed, train_mode in zip(splits, pairs, seeds, [s == "train" for s in splits]):
        csv = os.path.join(paths["data_splits"], f"{split}.csv")
        if not os.path.exists(csv):
            raise FileNotFoundError(f"Missing {csv}. Run `python main.py prepare` first.")
        df = pd.read_csv(csv)
        tfm = get_train_transform(IMG_SIZE) if train_mode else get_eval_transform(IMG_SIZE)
        ds = SignaturePairDataset(df, transform=tfm, pairs_per_epoch=n_pairs, seed=seed)
        loaders.append(DataLoader(ds, batch_size=BATCH_SIZE, shuffle=train_mode,
                                  num_workers=num_workers,
                                  persistent_workers=num_workers > 0,
                                  pin_memory=pin))
    return loaders


def cmd_train(args):
    import torch.optim as optim
    from src.model import SiameseEncoder
    from src.losses import ContrastiveLoss
    from src.trainer import train_model

    set_seed(SEED)
    device = get_device()
    paths = ensure_project_dirs(PROJECT_ROOT)
    print(f"Device: {device}")

    train_loader, val_loader = _make_loaders(
        paths, ["train", "val"], [args.train_pairs, args.val_pairs], args.workers, [SEED, 43])

    model = SiameseEncoder().to(device)
    criterion = ContrastiveLoss(margin=1.0)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    model, history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device=device, epochs=args.epochs, patience=args.patience, threshold=DIST_THRESHOLD,
        checkpoint_path=os.path.join(paths["checkpoints"], "best_model.pt"),
        history_path=os.path.join(paths["metrics"], "training_history.json"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train"); axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Contrastive Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history["train_acc"], label="Train"); axes[1].plot(history["val_acc"], label="Val")
    axes[1].set_title("Verification Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(paths["figures"], "training_curves.png"), dpi=150)
    plt.close(fig)
    print("Best checkpoint:", os.path.join(paths["checkpoints"], "best_model.pt"))


# --------------------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------------------

def cmd_evaluate(args):
    import numpy as np
    import seaborn as sns
    import torch
    from src.model import SiameseEncoder
    from src.evaluator import (collect_embeddings_and_distances, compute_metrics,
                               compute_roc_auc, compute_tsne, save_metrics)

    set_seed(SEED)
    device = get_device()
    paths = ensure_project_dirs(PROJECT_ROOT)

    (test_loader,) = _make_loaders(paths, ["test"], [args.test_pairs], args.workers, [44])

    ckpt = os.path.join(paths["checkpoints"], "best_model.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"No checkpoint at {ckpt}. Run `python main.py train` first.")
    model = SiameseEncoder().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    print("Loaded checkpoint:", ckpt)

    distances, cos_sims, labels, emb_a_all, _ = collect_embeddings_and_distances(model, test_loader, device)
    metrics = compute_metrics(distances, labels, DIST_THRESHOLD)
    fpr, tpr, roc_auc = compute_roc_auc(distances, labels)
    metrics["auc"] = roc_auc

    for k in ("accuracy", "precision", "recall", "f1", "auc"):
        print(f"Test {k:<10s}: {metrics[k]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve"); axes[0].legend()
    sns.heatmap(np.array(metrics["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred: Non-match", "Pred: Match"],
                yticklabels=["True: Non-match", "True: Match"], ax=axes[1])
    axes[1].set_title("Confusion Matrix")
    axes[2].hist(cos_sims[labels == 1], bins=30, alpha=0.6, label="Genuine pairs")
    axes[2].hist(cos_sims[labels == 0], bins=30, alpha=0.6, label="Forged/non-match pairs")
    axes[2].set_title("Cosine Similarity Distribution")
    axes[2].set_xlabel("Cosine similarity"); axes[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(paths["figures"], "evaluation_summary.png"), dpi=150)
    plt.close(fig)

    n = min(400, len(emb_a_all))
    proj = compute_tsne(emb_a_all[:n], seed=SEED)
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(proj[:, 0], proj[:, 1], c=labels[:n], cmap="coolwarm", alpha=0.7)
    ax.set_title("t-SNE of Signature Embeddings")
    plt.colorbar(scatter, label="pair label")
    plt.tight_layout()
    plt.savefig(os.path.join(paths["figures"], "tsne_embeddings.png"), dpi=150)
    plt.close(fig)

    out = os.path.join(paths["metrics"], "metrics.json")
    save_metrics(metrics, out)
    print("Metrics saved to", out)
    print("Figures saved to", paths["figures"])


# --------------------------------------------------------------------------------------
# infer
# --------------------------------------------------------------------------------------

def cmd_infer(args):
    import numpy as np
    import torch
    from PIL import Image
    from src.model import SiameseEncoder
    from src.transforms import get_eval_transform
    from src.inference import predict_pair, SiameseGradCAM

    set_seed(SEED)
    device = get_device()
    paths = ensure_project_dirs(PROJECT_ROOT)
    transform = get_eval_transform(IMG_SIZE)

    model = SiameseEncoder().to(device)
    ckpt = os.path.join(paths["checkpoints"], "best_model.pt")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        print("Loaded checkpoint:", ckpt)
    else:
        print("WARNING: no checkpoint found — using an untrained head. Run `main.py train` first.")
    model.eval()

    result = predict_pair(model, args.image_a, args.image_b, transform, device, threshold=DIST_THRESHOLD)
    for k, v in result.items():
        print(f"{k}: {v}")

    gradcam = SiameseGradCAM(model)
    tensor_a = transform(Image.open(args.image_a).convert("L")).unsqueeze(0).to(device)
    tensor_b = transform(Image.open(args.image_b).convert("L")).unsqueeze(0).to(device)
    cam = gradcam.generate(tensor_a, reference_tensor=tensor_b)

    orig = np.array(Image.open(args.image_a).convert("L").resize((IMG_SIZE, IMG_SIZE)))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(orig, cmap="gray"); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(orig, cmap="gray"); axes[1].imshow(cam, cmap="jet", alpha=0.5)
    axes[1].set_title("Grad-CAM Overlay"); axes[1].axis("off")
    plt.tight_layout()
    out = os.path.join(paths["figures"], "gradcam_example.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Grad-CAM overlay saved to", out)

    pred_path = os.path.join(paths["predictions"], "last_prediction.json")
    with open(pred_path, "w") as f:
        json.dump({"image_a": args.image_a, "image_b": args.image_b, **result}, f, indent=2)
    print("Prediction saved to", pred_path)


# --------------------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------------------

def cmd_app(args):
    # app.py builds `demo` at import time (Spaces expects a module-level Blocks), so reuse
    # it rather than calling build_app() again and loading the checkpoint twice.
    from app import demo
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


def cmd_all(args):
    cmd_prepare(args)
    cmd_train(args)
    cmd_evaluate(args)


def build_parser():
    p = argparse.ArgumentParser(prog="main.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    # Decoding + resizing PNGs is the bottleneck, not the GPU, so workers pay off: measured
    # ~2x faster than workers=0 over 3 epochs even on Windows, where spawn re-imports this
    # module per worker (safe only because of the __main__ guard at the bottom).
    default_workers = 4

    def add_common(sp, training=False):
        sp.add_argument("--workers", type=int, default=default_workers,
                        help=f"DataLoader worker processes (default: {default_workers})")
        if training:
            sp.add_argument("--epochs", type=int, default=20)
            sp.add_argument("--patience", type=int, default=5)
            sp.add_argument("--lr", type=float, default=1e-4)
            sp.add_argument("--train-pairs", type=int, default=4000)
            sp.add_argument("--val-pairs", type=int, default=800)

    sp = sub.add_parser("prepare", help="locate/install CEDAR, run EDA, write writer-level splits")
    sp.add_argument("--source", help="URL, .zip/.rar archive, or folder holding full_org/ and full_forg/")
    add_common(sp)
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("train", help="train the Siamese encoder")
    add_common(sp, training=True)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate", help="evaluate the best checkpoint on held-out writers")
    sp.add_argument("--test-pairs", type=int, default=800)
    add_common(sp)
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("infer", help="verify a single pair of signature images")
    sp.add_argument("image_a")
    sp.add_argument("image_b")
    sp.set_defaults(func=cmd_infer)

    sp = sub.add_parser("app", help="launch the Gradio UI")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=7860)
    sp.add_argument("--share", action="store_true", help="expose a PUBLIC gradio.live tunnel")
    sp.set_defaults(func=cmd_app)

    sp = sub.add_parser("all", help="prepare -> train -> evaluate")
    sp.add_argument("--source", help="URL, .zip/.rar archive, or folder holding full_org/ and full_forg/")
    sp.add_argument("--test-pairs", type=int, default=800)
    add_common(sp, training=True)
    sp.set_defaults(func=cmd_all)

    return p


if __name__ == "__main__":
    # Required on Windows: DataLoader workers spawn fresh interpreters that re-import
    # this module, and without the guard each one would re-run the pipeline.
    args = build_parser().parse_args()
    args.func(args)
