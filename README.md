# SatyaLens

**Is this video real, or was it made by AI? And does motion help to find out?**

SatyaLens compares four neural networks on the same videos. The chosen model runs in a small web page that answers in Nepali: *AI-made*, *real* or *not sure*. It checks only the picture, not the sound.

![How the project works](docs/pipeline.png)

## Start the web page

**Windows:** install [Python](https://www.python.org/downloads/) 3.11 or newer and double-click `start_demo.bat`. The first start installs the packages and needs internet. After that it works offline.

**Mac and Linux:**

```
pip install -r requirements-demo.txt
python app/app.py
```

The page opens at http://127.0.0.1:7860. It accepts videos of up to 60 seconds and 100 MB. Three test videos are in `app/examples`.

## Results

F1 scores on 800 test videos. *Unseen tools* are two AI video generators that no model saw in training.

| Model | What it sees | Known tools | Unseen tools | All | Time per clip* |
|---|---|---|---|---|---|
| **CNN** (ResNet-18) | single frames | 0.958 | 0.916 | 0.937 | **3.9 ms** |
| CNN-LSTM | frames in order | **0.972** | 0.908 | 0.941 | 5.5 ms |
| 3D CNN (R(2+1)D-18) | frames and motion | 0.966 | **0.930** | **0.948** | 19.3 ms |
| Motion-only 3D CNN | only the changes between frames | 0.954 | 0.879 | 0.918 | 18.6 ms |

\* On a Tesla T4 GPU, without reading the video.

- Motion contains information, but the 3D CNN was not clearly better than the simple CNN on unseen tools (McNemar test, p = 0.51).
- The web page uses the CNN. Our rule was to take the fastest model within 0.02 of the best average score.
- With the answer "not sure", the share of real videos called AI-made falls from 6% to 1.5% on known tools and from 6% to 4% on unseen tools.

To calculate these numbers again from our saved answers (a few seconds, no GPU):

```
pip install -r requirements.txt
python scripts/analyse_results.py
```

## Limits

- The result can be wrong. It is not proof.
- Real and AI-made videos in the dataset also differ in topic and movement, so the scores may be too optimistic for other videos.
- The models differ in size and pretraining, so motion is not the only reason for different scores.
- Results on newer AI tools can be worse.

## Folders

| Folder | Content |
|---|---|
| `app/` | web page, trained CNN (`winner.pt`), example videos |
| `src/` | models, training, frame sampling, "not sure" rule, heatmap |
| `scripts/` | steps of the experiment |
| `data/` | list of the 4,000 videos and their groups |
| `results/` | answers of every model, training logs and result tables |
| `tests/` | quick checks of the code |

## Repeat the experiment

You need a GPU (we used Google Colab), [FFmpeg](https://ffmpeg.org/) and about 12 GB of disk space, not counting the Python packages.

```
python scripts/prepare_data.py
python scripts/train.py cnn
python scripts/train.py cnn_lstm
python scripts/train.py cnn3d
python scripts/train.py motion
python scripts/compress_videos.py
python scripts/evaluate.py
python scripts/measure_speed.py
python scripts/make_decision_rule.py
python scripts/analyse_results.py
```

The videos, frame files (`.npy`) and checkpoints are too big for GitHub. These scripts create them in `data/` and `checkpoints/`. A new training can give slightly different scores.

## Data

[GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini) (MIT licence). We used 2,000 real and 2,000 AI-made videos.
