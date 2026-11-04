"""Training loop with Adam + ReduceLROnPlateau, early stopping, best-checkpointing,
and optional mixed precision (AMP) on GPU."""

import copy
import json
import os

import torch
from tqdm.auto import tqdm


def compute_accuracy(distances, labels, threshold):
    preds = (distances < threshold).float()
    return (preds == labels).float().mean().item()


def run_epoch(model, loader, criterion, device, optimizer=None, threshold=0.5, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, total_acc, n_batches = 0.0, 0.0, 0
    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for img_a, img_b, label in tqdm(loader, leave=False):
            img_a, img_b, label = img_a.to(device), img_b.to(device), label.to(device)

            if is_train:
                optimizer.zero_grad()

            if scaler is not None and is_train:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    emb_a, emb_b = model(img_a, img_b)
                    loss, dist = criterion(emb_a, emb_b, label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                emb_a, emb_b = model(img_a, img_b)
                loss, dist = criterion(emb_a, emb_b, label)
                if is_train:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item()
            total_acc += compute_accuracy(dist.detach(), label, threshold)
            n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                 device, epochs=20, patience=5, threshold=0.5,
                 checkpoint_path="outputs/checkpoints/best_model.pt",
                 history_path=None):
    """Trains, early-stops on stagnant val loss, and always keeps the best checkpoint."""
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, threshold, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, None, threshold)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, checkpoint_path)
            epochs_no_improve = 0
            print(f"  -> New best model saved (val_loss={val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    if history_path:
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

    return model, history
