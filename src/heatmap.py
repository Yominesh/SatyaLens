"""Occlusion heatmap: cover one square at a time and see how the output changes."""
import cv2
import numpy as np
import torch

GRID = 7
SQUARE = 16
SHOWN_FRAMES = [0, 5, 10, 15]


@torch.no_grad()
def get_logits(model, clips):
    device = next(model.parameters()).device
    x = torch.from_numpy(clips).permute(0, 4, 1, 2, 3).to(device).float() / 255
    with torch.autocast(device.type, enabled=device.type == 'cuda'):
        return model(x).float().cpu().numpy()


def make_heatmap(model, clip):
    """clip: (16, 112, 112, 3). Returns four frames with the important areas in red."""
    normal = get_logits(model, clip[None])[0]
    average_colour = clip.reshape(-1, 3).mean(axis=0).astype(np.uint8)

    changes = np.zeros((GRID, GRID))
    for row in range(GRID):
        covered = np.repeat(clip[None], GRID, axis=0)
        top = row * SQUARE
        for col in range(GRID):
            left = col * SQUARE
            covered[col, :, top:top + SQUARE, left:left + SQUARE] = average_colour
        changes[row] = normal - get_logits(model, covered)

    # keep only the squares that supported the answer
    if normal < 0:
        changes = -changes
    important = np.clip(changes, 0, None)
    if important.max() > 0:
        important = important / important.max()

    size = 336
    mask = cv2.resize(important.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    mask = 0.6 * np.clip(mask, 0, 1)[..., None]
    red = np.array([255, 0, 0], dtype=np.float32)
    pictures = []
    for k in SHOWN_FRAMES:
        frame = cv2.resize(clip[k], (size, size)).astype(np.float32)
        pictures.append((frame * (1 - mask) + red * mask).astype(np.uint8))
    return pictures
