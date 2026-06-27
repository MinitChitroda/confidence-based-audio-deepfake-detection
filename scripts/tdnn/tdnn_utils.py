import torch
import librosa
import numpy as np


SAMPLE_RATE = 16000
N_MELS = 40


def extract_logmel(waveform):
    """
    Takes full 16k waveform.
    Returns log-mel tensor shaped [1, 40, T]
    """

    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel).astype(np.float32)

    # normalize (same style as confidence stage)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

    # shape: [MELS, T] → [1, MELS, T]
    tensor = torch.tensor(mel_db).unsqueeze(0)

    return tensor


def run_tdnn(model, audio_path, device="cpu"):
    """
    Runs TDNN on full audio.
    Returns probability (real/fake).
    """

    waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE)

    features = extract_logmel(waveform).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(features)
        prob = torch.sigmoid(logits).item()

    return prob
