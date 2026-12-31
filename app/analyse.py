import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.figure import Figure

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / 'src'))
from decision import decide, load_rule
from heatmap import get_logits, make_heatmap
from models import CNN
from video import prepare

PIECE_SECONDS = 5    # the model was trained on 5-second videos
MIN_LAST = 2         # a last piece shorter than this joins the one before
MAX_SECONDS = 60
MAX_MB = 100
FRAMES = 16


class VideoProblem(Exception):
    """Raised with the name of a message in app.py."""


device = 'cuda' if torch.cuda.is_available() else 'cpu'
rule = load_rule(APP / 'decision_rule.json')
text = json.loads((APP / 'nepali_text.json').read_text(encoding='utf-8'))
if not (APP / 'winner.pt').exists():
    raise SystemExit('The trained model is missing. Put winner.pt in the app folder.')
model = CNN(pretrained=False)
model.load_state_dict(torch.load(APP / 'winner.pt', map_location='cpu'))
model = model.to(device).eval()


def cut(total, fps):
    """Frame numbers (first, end) of each 5-second piece."""
    size = max(1, round(PIECE_SECONDS * fps))
    edges = list(range(0, total, size)) + [total]
    if len(edges) > 2 and edges[-1] - edges[-2] < MIN_LAST * fps:
        edges.pop(-2)
    return list(zip(edges[:-1], edges[1:]))


def read_pieces(path, total=None):
    """16 frames from every piece, prepared in the same way as for training."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:    # missing or wrong in some files
        fps = 24
    if total is None:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 1 <= total <= 10**5:
            total = 10**5
        if total < 10**5 and total / fps > MAX_SECONDS + 1:
            raise VideoProblem('long')
    pieces = cut(total, fps)
    wanted = [np.linspace(a, b - 1, FRAMES).round().astype(int).tolist() for a, b in pieces]
    needed = {k for piece in wanted for k in piece}
    last = wanted[-1][-1]
    saved = {}
    i = 0
    while i <= last and i <= (MAX_SECONDS + 1) * fps and video.grab():
        if i in needed:
            ok, image = video.retrieve()
            if not ok:
                break
            saved[i] = prepare(image)
        i += 1
    video.release()
    if i <= last:
        # fewer frames than the header says
        if i > MAX_SECONDS * fps:
            raise VideoProblem('long')
        if i == 0 or i == total:
            raise VideoProblem('broken')
        return read_pieces(path, total=i)
    if total / fps < 0.5:
        raise VideoProblem('short')
    clips = np.stack([np.stack([saved[k] for k in piece]) for piece in wanted])
    return clips, [(a / fps, b / fps) for a, b in pieces]


def draw_timeline(times, chances):
    fig = Figure(figsize=(8, 2.6), dpi=110)
    ax = fig.subplots()
    for (start, end), chance in zip(times, chances):
        ax.plot([start, end], [chance * 100] * 2, lw=5, color='#257de0', solid_capstyle='butt')
        ax.text((start + end) / 2, chance * 100 + (12 if chance < 0.5 else -12), f'{chance:.0%}',
                ha='center', va='center', fontsize=9, zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    for limit, name in [(rule['high'], 'AI-made\nabove'), (rule['low'], 'Real\nbelow')]:
        ax.axhline(limit * 100, ls=':', color='#666666', lw=1.2)
        ax.text(1.01, limit * 100, name, transform=ax.get_yaxis_transform(),
                va='center', fontsize=8, color='#555555')
    ax.set(xlim=(0, times[-1][1]), ylim=(-3, 106), xlabel='Time in the video (seconds)',
           ylabel='Chance of AI (%)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


def analyse_video(path):
    began = time.time()
    path = Path(path)
    if path.stat().st_size > MAX_MB * 1024 * 1024:
        raise VideoProblem('big')
    clips, times = read_pieces(path)
    logits = np.concatenate([get_logits(model, clips[i:i + 4]) for i in range(0, len(clips), 4)])
    answer, chance = decide(logits.mean(), rule)
    worst = int(np.argmax(logits))
    return {'answer': answer,
            'chance_ai': chance,
            'sentence': text[answer],
            'warning': text['warning'],
            'timeline': draw_timeline(times, [decide(x, rule)[1] for x in logits]),
            'pictures': make_heatmap(model, clips[worst]),
            'worst_piece': times[worst],
            'seconds': time.time() - began}
