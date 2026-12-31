"""Train one model, for example: python scripts/train.py cnn"""
import sys

from common import (CHECKPOINTS, MODEL_NAMES, RESULTS, load_frames, load_videos,
                    load_weights, make_model)
from models import CNNLSTM
from training import set_seed, train

if len(sys.argv) != 2 or sys.argv[1] not in MODEL_NAMES:
    sys.exit(f'Choose one model: {", ".join(MODEL_NAMES)}')
name = sys.argv[1]

set_seed()
if name == 'cnn_lstm':
    # starts from the trained CNN, so train that one first
    model = CNNLSTM(load_weights('cnn'))
else:
    model = make_model(name, pretrained=True)

CHECKPOINTS.mkdir(exist_ok=True)
train(model, load_videos(), load_frames(),
      checkpoint=CHECKPOINTS / f'{name}_best.pt',
      log_file=RESULTS / 'training_logs' / f'{name}.csv')
