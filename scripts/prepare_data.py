"""Download the videos, split them into groups and save 16 frames per video."""
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from common import DATA, RAW, TABLES
from video import sample_frames

SEED = 42
FROZEN = 0.5    # mean pixel change (0 to 255) below this counts as a still step

# HunyuanVideo and LTX-Video are only used in test_new, so no model trains on them
PLAN = {
    'train': {'real': 1400, 'cogvideox': 700, 'easyanimate': 700},
    'val': {'real': 200, 'cogvideox': 100, 'easyanimate': 100},
    'test_known': {'real': 200, 'cogvideox': 100, 'easyanimate': 100},
    'test_new': {'real': 200, 'hunyuanvideo': 100, 'ltxvideo': 100},
}


def download():
    if RAW.exists():
        return
    file = hf_hub_download('l8cv/GenBuster-200K-mini', 'GenBuster-200K-mini.zip',
                           repo_type='dataset', local_dir=DATA)
    with zipfile.ZipFile(file) as z:
        z.extractall(RAW)
    Path(file).unlink()


def list_videos():
    rows = []
    for file in sorted(RAW.rglob('*.mp4')):
        # train/real/x.mp4 or train/fake/<tool>/x.mp4
        parts = file.relative_to(RAW).parts
        fake = parts[1] == 'fake'
        rows.append({'path': '/'.join(parts), 'label': int(fake),
                     'tool': parts[2] if fake else 'real'})
    return pd.DataFrame(rows)


def split_videos(all_videos):
    shuffled = {tool: group.sample(frac=1, random_state=SEED)
                for tool, group in all_videos.groupby('tool')}
    used = dict.fromkeys(shuffled, 0)
    groups = []
    for split, counts in PLAN.items():
        for tool, n in counts.items():
            group = shuffled[tool].iloc[used[tool]:used[tool] + n]
            groups.append(group.assign(split=split))
            used[tool] += n
    videos = pd.concat(groups).sample(frac=1, random_state=SEED).reset_index(drop=True)
    videos.insert(0, 'video_id', [f'{i:05d}' for i in range(1, len(videos) + 1)])
    return videos


def save_frames(videos):
    frames = np.lib.format.open_memmap(DATA / 'frames.npy', mode='w+', dtype=np.uint8,
                                       shape=(len(videos), 16, 112, 112, 3))
    with ThreadPoolExecutor(4) as pool:
        clips = pool.map(lambda path: sample_frames(RAW / path), videos.path)
        for i, clip in enumerate(clips):
            frames[i] = clip
            if (i + 1) % 100 == 0:
                print(f'{i + 1} of {len(videos)} videos')
    frames.flush()
    return frames


def save_motion_scale(videos, frames):
    """Standard deviation of the frame differences, per colour, training videos only."""
    total = np.zeros(3)
    squares = np.zeros(3)
    count = 0
    for i in np.flatnonzero(videos.split == 'train'):
        clip = frames[i].astype(np.float64) / 255
        difference = (clip[1:] - clip[:-1]).reshape(-1, 3)
        total += difference.sum(axis=0)
        squares += (difference ** 2).sum(axis=0)
        count += len(difference)
    scale = np.sqrt(squares / count - (total / count) ** 2)
    (DATA / 'motion_stats.json').write_text(json.dumps({'scale': scale.tolist()}))


def save_movement(videos, frames):
    """How much each video moves, and how many of its 15 steps are still."""
    table = videos[['video_id', 'tool', 'label', 'split']].copy()
    changes = []
    for clip in frames:
        clip = clip.astype(np.int16)
        changes.append(np.abs(clip[1:] - clip[:-1]).mean(axis=(1, 2, 3)))
    changes = np.array(changes)
    table['movement'] = changes.mean(axis=1)
    table['frozen_steps'] = (changes < FROZEN).sum(axis=1)
    table.to_csv(TABLES / 'still_videos.csv', index=False)


if __name__ == '__main__':
    download()
    videos = split_videos(list_videos())
    videos.to_csv(DATA / 'videos.csv', index=False)
    print(pd.crosstab(videos.split, videos.tool))
    frames = save_frames(videos)
    save_motion_scale(videos, frames)
    save_movement(videos, frames)
