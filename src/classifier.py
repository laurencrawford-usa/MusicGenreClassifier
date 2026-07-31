import kagglehub
import os
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import IPython.display as ipd
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset

# Download latest version of KaggleHub and Librosa
#!pip install --upgrade kagglehub
#!pip install librosa

#classifier constants
BATCH_SIZE = 32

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

TARGET_WIDTH = 1292

# loop through df
for _, row in df.iterrows():

    # load, normalize and create mel spectograms
    try:
        y, sr = librosa.load(row["full_path"], sr=None)

        # normalize volume
        peak = np.abs(y).max()
        if peak > 0:
            y = y / peak * 0.99

        # trim any dead space
        y, trim_index = librosa.effects.trim(y, top_db=30)

        # create spectograms
        # can adjust n_mels for more detail
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels = 128)

        # normalize spectogram values
        mel_db = librosa.power_to_db(mel)

        # ensure all arrays have the exact same width
        if mel_db.shape[1] > TARGET_WIDTH:
            mel_db = mel_db[:, :TARGET_WIDTH]

        elif mel_db.shape[1] < TARGET_WIDTH:
            padding = TARGET_WIDTH - mel_db.shape[1]
            mel_db = np.pad(
                mel_db, 
                pad_width= ((0, 0), (0, padding)), 
                mode= 'constant', 
                constant_values= mel_db.min()
            )
            
        # append spectograms and labels to lists
        mel_spectrograms.append(mel_db)
        labels.append(row["class"])

    # print filenames that don't load
    except Exception as e:
        print(f"Skipping {row['filename']}: {e}")

print(mel_spectrograms[0])
print(labels[0])

# create arrays
mel_spec_array = np.array(mel_spectrograms)
labels_array = np.array(labels)

# encode labels as integers
encoder = LabelEncoder()
int_labels_array = encoder.fit_transform(labels_array)
print(int_labels_array)

# split into training and testing
X = mel_spec_array
y = int_labels_array

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# convert to pytorch tensors

#spectograms should be floats
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# ids should be integers (torch.long)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# check to make sure everything is correct
print(X_train.shape)
print(y_train.shape)

print(X_train.dtype)
print(y_train.dtype)

print(X_test.shape)
print(y_test.shape)

print(X_test.dtype)
print(y_test.dtype)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Quick sanity checks so you can see shapes/sizes before modeling.
print("Train size:", len(train_dataset))
print("Test size:", len(test_dataset))

x_batch, y_batch = next(iter(train_loader))
print("Batch shapes:", x_batch.shape, y_batch.shape)





# for transformer, transpose time frames and mel values (for transformer, each time frame is a token w/ 128 mel values)
# we need format (batch, time frame, mel values)
# X_train_tensor = X_train_tensor.transpose(1, 2)
