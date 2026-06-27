import torch
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
N_MELS = 40


class SceneFakeTDNNDataset(Dataset):
    def __init__(self, metadata_path, augment=False):
        self.df = pd.read_excel(metadata_path)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        audio_path = row["file_path"]

        # Convert Windows path to WSL path
        if audio_path.startswith("E:\\"):
            audio_path = audio_path.replace("E:\\", "/mnt/e/")
            audio_path = audio_path.replace("\\", "/")

        label = 1 if row["label"] == "fake" else 0

        # Load full audio
        y, _ = librosa.load(audio_path, sr=SAMPLE_RATE)

        TARGET_SECONDS = 4
        TARGET_SAMPLES = SAMPLE_RATE * TARGET_SECONDS

        if len(y) < TARGET_SAMPLES:
            y = np.pad(y, (0, TARGET_SAMPLES - len(y)))
        else:
            y = y[:TARGET_SAMPLES]


        # Optional small augmentation
        if self.augment and np.random.rand() < 0.2:
            noise = np.random.normal(0, 0.005, len(y))
            y = y + noise

        # Extract log-mel
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_mels=N_MELS
        )

        mel_db = librosa.power_to_db(mel).astype(np.float32)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        features = torch.tensor(mel_db)

        return features, torch.tensor(label).float()
