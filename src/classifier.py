print("Hello World")

import kagglehub
import os
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import IPython.display as ipd
from pathlib import Path
import pandas as pd


# Download latest version of KaggleHub and Librosa
#!pip install --upgrade kagglehub
#!pip install librosa

# Download Dataset
path = kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")
print("Path to dataset files:", path)

# view all genres
genres = list(os.listdir(f'{path}/Data/genres_original/'))
print(genres)

# try loading one file
# librosa.load returns 2 values, waveform sample (y) and sample rate (sr)
# y is a series of amplitude measurements.  There are sr measurements per second.
y, sr = librosa.load(f'{path}/Data/genres_original/country/country.00003.wav')

# inspect length and shapes
print('y:', y)
print('y shape: ', np.shape(y))
print('Sample Rate (Hz):', sr)

# clips should all be close to 30 seconds
print('Length of Audio:', 661408/22050)

# define extension type
audio_extensions = {".wav"}

# create a list of paths for .wav files w/ genre labels
paths = [
    (p.parts[-2], p.name, str(p))
    for p in Path(path).rglob("*.*")
    if p.suffix.lower() in audio_extensions
]

# put paths into data frame sorted alphabetically by genre
df = pd.DataFrame(paths, columns=["class", "filename", "full_path"])
df = df.sort_values("class").reset_index(drop=True)

print(df.head())

# load each file, normalize volume, and creat mel spectograms
# jazz00054 won't load so I skipped files that wouldn't load and print the file names

mel_spectrograms = []
labels = []

# loop through df
for _, row in df.iterrows():

    # load, normalize and create mel spectograms
    try:
        y, sr = librosa.load(row["full_path"], sr=None)

        # Remove leading/trailing silence
        y, trim_index = librosa.effects.trim(y, top_db=30)

        peak = np.abs(y).max()
        if peak > 0:
            y = y / peak * 0.99

        # can adjust n_mels for more detail
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels = 128)

        # append spectograms and labels to lists
        mel_spectrograms.append(mel)
        labels.append(row["class"])

    # print filenames that don't load
    except Exception as e:
        print(f"Skipping {row['filename']}: {e}")

print(mel_spectrograms[0])
print(labels[0])
