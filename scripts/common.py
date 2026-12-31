"""Folders and helpers used by all scripts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RAW = DATA / 'raw'
APP = ROOT / 'app'
CHECKPOINTS = ROOT / 'checkpoints'
RESULTS = ROOT / 'results'
TABLES = RESULTS / 'tables'
sys.path.insert(0, str(ROOT / 'src'))

MODEL_NAMES = ['cnn', 'cnn_lstm', 'cnn3d', 'motion']


def load_videos():
    return pd.read_csv(DATA / 'videos.csv', dtype={'video_id': str})


def load_frames(name='frames'):
    return np.load(DATA / f'{name}.npy', mmap_mode='r')


def make_model(name, pretrained=False):
    from models import CNN, CNN3D, CNNLSTM, MotionOnly
    if name == 'cnn':
        return CNN(pretrained)
    if name == 'cnn_lstm':
        return CNNLSTM()
    if name == 'cnn3d':
        return CNN3D(pretrained)
    scale = json.loads((DATA / 'motion_stats.json').read_text())['scale']
    return MotionOnly(scale, pretrained)


def load_weights(name):
    import torch
    weights = torch.load(CHECKPOINTS / f'{name}_best.pt', map_location='cpu')
    # checkpoints from our Colab training also hold the optimizer
    return weights.get('model', weights)


def load_trained(name):
    model = make_model(name)
    model.load_state_dict(load_weights(name))
    return model.eval()
