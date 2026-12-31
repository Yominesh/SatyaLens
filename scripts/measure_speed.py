"""Median time for one clip of 16 frames, without reading the video."""
import time

import numpy as np
import pandas as pd
import torch

from common import MODEL_NAMES, TABLES, load_trained
from training import device, use_amp

# the first runs are slower, so they are not counted
WARM_UP, RUNS = (30, 50) if use_amp else (3, 10)


@torch.no_grad()
def measure(model):
    x = torch.rand(1, 3, 16, 112, 112, device=device)
    times = []
    for i in range(WARM_UP + RUNS):
        if use_amp:
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device.type, enabled=use_amp):
            model(x)
        if use_amp:
            torch.cuda.synchronize()
        if i >= WARM_UP:
            times.append(1000 * (time.perf_counter() - start))
    return np.median(times)


models = {name: load_trained(name).to(device) for name in MODEL_NAMES}
times = {name: [] for name in MODEL_NAMES}
for turn in range(3):
    # start each turn with a different model
    for name in MODEL_NAMES[turn:] + MODEL_NAMES[:turn]:
        times[name].append(measure(models[name]))

rows = []
for name, model in models.items():
    size = sum(v.numel() * v.element_size() for v in model.state_dict().values()) / 1e6
    rows.append({'model': name, f'{"gpu" if use_amp else "cpu"}_ms': round(np.median(times[name]), 1),
                 'size_MB': round(size, 1)})
speed = pd.DataFrame(rows)
print(speed.to_string(index=False))
if use_amp:
    speed.to_csv(TABLES / 'speed.csv', index=False)
