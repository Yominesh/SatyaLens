"""Compress the test videos with H.264 at three quality levels. Needs FFmpeg."""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import DATA, RAW, load_videos
from video import sample_frames

videos = load_videos()
test_paths = videos.path[videos.split.isin(['test_known', 'test_new'])]


def compress(path, crf):
    with tempfile.TemporaryDirectory() as folder:
        output = f'{folder}/video.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(RAW / path), '-c:v', 'libx264',
                        '-crf', str(crf), '-pix_fmt', 'yuv420p', '-an', output], check=True)
        return sample_frames(output)


for crf in [23, 32, 40]:
    with ThreadPoolExecutor(2) as pool:
        clips = list(pool.map(lambda path: compress(path, crf), test_paths))
    np.save(DATA / f'frames_crf{crf}.npy', np.stack(clips))
    print(f'CRF {crf} finished')
