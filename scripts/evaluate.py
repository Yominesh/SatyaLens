"""Run the trained models on all tests and save every answer in results/."""
import numpy as np
import pandas as pd

from common import MODEL_NAMES, RESULTS, TABLES, load_frames, load_trained, load_videos
from training import predict

videos = load_videos()
frames = load_frames()
test_rows = np.flatnonzero(videos.split.isin(['test_known', 'test_new']))
val_rows = np.flatnonzero(videos.split == 'val')
test_videos = videos.iloc[test_rows]


def answers(name, test, logits):
    table = test_videos[['video_id', 'label', 'tool']].copy()
    table.insert(1, 'model', name)
    table.insert(2, 'test', test)
    table['logit'] = logits
    table['score'] = 1 / (1 + np.exp(-logits))
    return table


for name in MODEL_NAMES:
    model = load_trained(name)
    normal = answers(name, 'all', predict(model, frames, test_rows))
    known = (test_videos.split == 'test_known').values
    tables = [normal[known].assign(test='known'), normal[~known].assign(test='new'), normal]

    for crf in [23, 32, 40]:
        compressed = load_frames(f'frames_crf{crf}')
        logits = predict(model, compressed, np.arange(len(compressed)))
        tables.append(answers(name, f'crf{crf}', logits))

    # frames in random order, repeated with three seeds
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(16) for _ in test_rows]
        logits = predict(model, frames, test_rows, orders)
        tables.append(answers(name, 'shuffled' if seed == 42 else f'shuffled_{seed}', logits))

    pd.concat(tables).to_csv(RESULTS / f'{name}.csv', index=False)
    print(f'{name} finished')

    if name == 'cnn':
        # needed for the "not sure" rule
        val = videos.iloc[val_rows][['video_id', 'label', 'tool']].copy()
        val['logit'] = predict(model, frames, val_rows)
        val.to_csv(TABLES / 'val_answers_cnn.csv', index=False)
