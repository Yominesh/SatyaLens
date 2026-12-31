import cv2
import numpy as np


def prepare(image, size=112):
    """Resize the short side to `size`, crop the centre, convert BGR to RGB."""
    h, w = image.shape[:2]
    scale = size / min(h, w)
    new_w = max(size, round(w * scale))
    new_h = max(size, round(h * scale))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top = (new_h - size) // 2
    left = (new_w - size) // 2
    image = image[top:top + size, left:left + size]
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def sample_frames(path, n=16, total=None):
    """Read n evenly spaced frames. Returns an array (n, 112, 112, 3)."""
    video = cv2.VideoCapture(str(path))
    if total is None:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            total = 10**6
    wanted = np.linspace(0, total - 1, n).round().astype(int).tolist()

    saved = {}
    i = 0
    while i <= wanted[-1] and video.grab():
        if i in wanted:
            ok, image = video.retrieve()
            if not ok:
                break
            saved[i] = prepare(image)
        i += 1
    video.release()

    if i <= wanted[-1]:
        # some files have fewer frames than the header says
        if i == 0:
            raise ValueError(f'Cannot read {path}')
        return sample_frames(path, n, total=i)
    return np.stack([saved[k] for k in wanted])
