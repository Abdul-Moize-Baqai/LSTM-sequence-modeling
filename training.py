"""Shared PyTorch training utilities with validation-based early stopping."""
import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def configure(seed=SEED, device="auto", threads=4):
    """Seed the experiment and choose CPU or CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Use --device cpu.")
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    return torch.device(device)


def make_loader(x, y, batch_size, shuffle=False, classification=False):
    x = torch.as_tensor(x, dtype=torch.long if classification else torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    return DataLoader(
        TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED), num_workers=0,
    )


def run_epoch(model, loader, loss_fn, device, optimizer=None, classification=False):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(x)
            loss = loss_fn(output, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.shape[0]
            count += y.shape[0]
            if classification:
                correct += ((output >= 0) == (y >= 0.5)).sum().item()
    return loss_sum / count, correct / count if classification else None


def fit_model(model, train_loader, val_loader, device, epochs, lr=1e-3,
              patience=3, classification=False):
    model.to(device)
    loss_fn = nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "val_loss": []}
    if classification:
        history.update(accuracy=[], val_accuracy=[])
    best_loss, best_epoch, stale = float("inf"), 0, 0
    best_weights = None
    for epoch in range(1, epochs + 1):
        loss, acc = run_epoch(model, train_loader, loss_fn, device, optimizer, classification)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device,
                                      classification=classification)
        history["loss"].append(loss)
        history["val_loss"].append(val_loss)
        message = f"Epoch {epoch:02d}/{epochs} | loss={loss:.6f} | val_loss={val_loss:.6f}"
        if classification:
            history["accuracy"].append(acc)
            history["val_accuracy"].append(val_acc)
            message += f" | acc={acc:.4f} | val_acc={val_acc:.4f}"
        print(message, flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}; restoring epoch {best_epoch}.", flush=True)
                break
    if best_weights is None:
        raise RuntimeError("Training did not produce a finite validation loss.")
    model.load_state_dict(best_weights)
    model.eval()
    return history, best_epoch


def predict(model, x, device, batch_size=256, classification=False):
    model.eval()
    x = torch.as_tensor(x, dtype=torch.long if classification else torch.float32)
    outputs = []
    with torch.inference_mode():
        for chunk in x.split(batch_size):
            result = model(chunk.to(device))
            if classification:
                result = torch.sigmoid(result)
            outputs.append(result.cpu().numpy())
    return np.concatenate(outputs)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
