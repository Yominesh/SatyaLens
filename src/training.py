import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

SEED = 42
BATCH_SIZE = 8
MAX_EPOCHS = 10
PATIENCE = 3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = device.type == 'cuda'


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_tensor(clips):
    """uint8 (batch, 16, 112, 112, 3) -> float (batch, 3, 16, 112, 112)"""
    x = torch.from_numpy(np.array(clips))
    return x.permute(0, 4, 1, 2, 3).to(device).float() / 255


@torch.no_grad()
def predict(model, frames, rows, orders=None):
    """Logits for the given rows. `orders` optionally changes the frame order."""
    model.to(device).eval()
    logits = []
    for start in range(0, len(rows), BATCH_SIZE):
        x = to_tensor(frames[rows[start:start + BATCH_SIZE]])
        if orders is not None:
            batch_orders = orders[start:start + BATCH_SIZE]
            x = torch.stack([clip[:, order] for clip, order in zip(x, batch_orders)])
        with torch.autocast(device.type, enabled=use_amp):
            logits.append(model(x).float().cpu())
    return torch.cat(logits).numpy()


def freeze_batchnorm(model):
    # batches of 8 are too small to update the pretrained statistics
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def train(model, videos, frames, checkpoint, log_file):
    """Train on 'train' and keep the epoch with the best AUC on 'val'."""
    train_rows = np.flatnonzero(videos.split == 'train')
    val_rows = np.flatnonzero(videos.split == 'val')
    labels = videos.label.values

    model.to(device)
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    loss_function = nn.BCEWithLogitsLoss()

    best_auc = -1
    epochs_without_progress = 0
    log = []
    for epoch in range(1, MAX_EPOCHS + 1):
        set_seed(SEED + epoch)
        order = np.random.permutation(train_rows)
        model.train()
        freeze_batchnorm(model)

        total_loss = 0
        for start in range(0, len(order), BATCH_SIZE):
            rows = order[start:start + BATCH_SIZE]
            x = to_tensor(frames[rows])
            y = torch.tensor(labels[rows], dtype=torch.float32, device=device)

            # mirror half of the videos, all 16 frames together
            flip = torch.rand(len(rows), device=device) < 0.5
            x[flip] = x[flip].flip(-1)

            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_function(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(rows)

        train_loss = total_loss / len(order)
        val_auc = roc_auc_score(labels[val_rows], predict(model, frames, val_rows))
        print(f'epoch {epoch}: loss {train_loss:.4f}, val AUC {val_auc:.4f}')
        log.append({'epoch': epoch, 'train_loss': train_loss, 'val_auc': val_auc})
        pd.DataFrame(log).to_csv(log_file, index=False)

        if val_auc > best_auc:
            best_auc = val_auc
            epochs_without_progress = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            epochs_without_progress += 1
            if epochs_without_progress == PATIENCE:
                break
