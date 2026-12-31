"""Quick checks with random data. Run: python tests/test_code.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import training
from decision import decide
from models import CNN, CNN3D, CNNLSTM, MotionOnly


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(3, 4, 3, stride=4)
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        return self.fc(self.conv(x).relu().mean((2, 3, 4))).squeeze(1)


def test_models():
    x = torch.rand(2, 3, 16, 112, 112)
    models = [CNN(False), CNNLSTM(), CNN3D(False), MotionOnly([1, 1, 1], False)]
    with torch.no_grad():
        for model in models:
            assert model.eval()(x).shape == (2,)

        # a still video has no motion, so its content must not matter
        still = x[:, :, :1].repeat(1, 1, 16, 1, 1)
        a, b = models[3](still)
        assert torch.isclose(a, b, atol=1e-5)

        # the CNN must not care about the frame order
        assert torch.allclose(models[0](x), models[0](x.flip(2)), atol=1e-4)


def test_training():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (24, 16, 112, 112, 3), dtype=np.uint8)
    videos = pd.DataFrame({'label': [0, 1] * 12, 'split': ['train'] * 16 + ['val'] * 8})
    training.MAX_EPOCHS = 2
    with tempfile.TemporaryDirectory() as folder:
        training.train(SmallModel(), videos, frames, f'{folder}/model.pt', f'{folder}/log.csv')
        assert len(pd.read_csv(f'{folder}/log.csv')) == 2
        SmallModel().load_state_dict(torch.load(f'{folder}/model.pt'))


def test_decision():
    rule = {'temperature': 1, 'low': 0.3, 'high': 0.9}
    assert decide(5, rule)[0] == 'ai'
    assert decide(0, rule)[0] == 'not_sure'
    assert decide(-5, rule)[0] == 'real'


if __name__ == '__main__':
    test_models()
    test_training()
    test_decision()
    print('All checks passed')
