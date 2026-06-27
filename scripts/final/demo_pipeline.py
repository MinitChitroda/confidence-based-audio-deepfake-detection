import sys
from unittest.mock import MagicMock
# Mock audiolab so pyrnnoise imports cleanly
sys.modules['audiolab'] = MagicMock()
sys.modules['audiolab.av'] = MagicMock()

import os
import hashlib
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
import librosa.display
import numpy as np
import shutil
import warnings
import soundfile as sf

from pyrnnoise.rnnoise import create, destroy, process_mono_frame

warnings.filterwarnings("ignore")

# Define project root dynamically
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts.tdnn.tdnn_utils import run_tdnn
from scripts.tdnn.tdnn_model import TDNNFakeDetector
from scripts.utils.confidence import generate_confidence_report
from scripts.utils.helpers import compute_final_output, stage2_usage

from scripts.utils.segment_analysis import (
    generate_segment_scores,
    summarize_segments,
    generate_histogram,
    generate_mel_proxy
)

STAGE1_DIR = os.path.join(PROJECT_ROOT, "output_stage1")
STAGE2_DIR = os.path.join(PROJECT_ROOT, "output_stage2")
TDNN_MODEL_PATH = os.path.join(PROJECT_ROOT, "tdnn_fake_detector.pt")

DEVICE = "cpu"

os.makedirs(STAGE1_DIR, exist_ok=True)
os.makedirs(STAGE2_DIR, exist_ok=True)

print("Loading TDNN model")

tdnn_model = TDNNFakeDetector()
tdnn_model.load_state_dict(torch.load(TDNN_MODEL_PATH, map_location=DEVICE))
tdnn_model.to(DEVICE)
tdnn_model.eval()

print("TDNN model ready\n")

def clean_output_dirs():
    for d in [STAGE1_DIR, STAGE2_DIR]:
        if os.path.exists(d):
            for name in os.listdir(d):
                p = os.path.join(d, name)
                try:
                    if os.path.isfile(p) or os.path.islink(p):
                        os.remove(p)
                    elif os.path.isdir(p):
                        shutil.rmtree(p)
                except Exception:
                    pass

def run_stage1(input_path):
    base = os.path.basename(input_path).replace(".wav", "")
    wav_out = os.path.join(STAGE1_DIR, base + ".wav")

    # Load audio at 48kHz (RNNoise native rate)
    y_48k, sr = librosa.load(input_path, sr=48000, mono=True)
    
    # Create RNNoise state
    state = create()
    
    # Process in chunks of 480 samples
    denoised_chunks = []
    for i in range(0, len(y_48k), 480):
        chunk = y_48k[i:i+480]
        if len(chunk) < 480:
            chunk = np.pad(chunk, (0, 480 - len(chunk)))
        
        # Clip and cast manually to ensure it satisfies pyrnnoise type assertions
        chunk_int16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        
        denoised_chunk, _ = process_mono_frame(state, chunk_int16)
        denoised_chunks.append(denoised_chunk)
        
    destroy(state)
    
    # Convert back to float32 and resample to 16kHz
    denoised_audio_int16 = np.concatenate(denoised_chunks)
    denoised_audio_float = denoised_audio_int16.astype(np.float32) / 32768.0
    denoised_16k = librosa.resample(denoised_audio_float, orig_sr=48000, target_sr=16000)
    
    # Save output
    sf.write(wav_out, denoised_16k, 16000)

    return wav_out

def run_stage2(stage1_audio):
    base = os.path.basename(stage1_audio).replace(".wav", "")
    output_path = os.path.join(STAGE2_DIR, base + "_stage2.wav")

    # Load audio
    y, sr = librosa.load(stage1_audio, sr=None)
    
    # Spectral subtraction to emulate FFT denoising (afftdn)
    stft = librosa.stft(y)
    magnitude, phase = librosa.magphase(stft)
    
    # Estimate noise magnitude as the mean of the bottom 10% magnitude frames
    mag_db = librosa.amplitude_to_db(magnitude)
    frame_energy = np.mean(mag_db, axis=0)
    quiet_frames = np.argsort(frame_energy)[:max(1, len(frame_energy) // 10)]
    noise_est = np.mean(magnitude[:, quiet_frames], axis=1, keepdims=True)
    
    # Subtract noise magnitude from signal magnitude
    magnitude_clean = np.maximum(magnitude - 1.5 * noise_est, 0.0)
    
    # Reconstruct audio
    stft_clean = magnitude_clean * phase
    y_clean = librosa.istft(stft_clean)
    
    # Save output
    sf.write(output_path, y_clean, sr)

    return output_path

def print_confidence(report):
    print("\nConfidence Analysis")
    print(f"Noise Level           : {report['noise_level']}")
    print(f"Confidence Score      : {report['confidence_score']:.4f}")
    print(f"Threshold             : {report['threshold']:.2f}")
    print(f"Decision              : {report['decision']}")
    
def ensure_wav(input_path):
    if input_path.endswith(".wav"):
        return input_path

    base = os.path.basename(input_path).split(".")[0]
    wav_path = os.path.join(PROJECT_ROOT, "temp", f"{base}.wav")
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    y, sr = librosa.load(input_path, sr=16000, mono=True)
    sf.write(wav_path, y, 16000)

    return wav_path

def process_audio(file_path):
    print("\n" + "="*70)
    print(f"Processing File: {file_path}")
    print("="*70)

    print("\nStage 1: Noise Reduction")
    stage1_output = run_stage1(file_path)
    print(f"Stage 1 Output Path: {stage1_output}")

    base = os.path.basename(file_path).replace(".wav", "").split(".")[0]

    plot_mel_spectrogram(
        file_path,
        "Original Audio - Mel Spectrogram",
        os.path.join(STAGE1_DIR, f"{base}_mel_original.png")
    )

    plot_mel_spectrogram(
        stage1_output,
        "Stage 1 Output - Mel Spectrogram",
        os.path.join(STAGE1_DIR, f"{base}_mel_stage1.png")
    )

    stage2_flag = stage2_usage(file_path)

    report = generate_confidence_report(file_path, stage2_flag)
    print_confidence(report)

    print("\nSegment-wise Confidence Analysis")

    from scripts.utils.segment_analysis import get_num_segments

    num_segments = get_num_segments(file_path, segment_duration=2)

    scores = generate_segment_scores(
        file_path,
        num_segments=num_segments,
        force_stage2=stage2_flag
    )
    plot_confidence_histogram(scores, file_path)
    plot_segment_trend(scores, file_path)
    summary = summarize_segments(scores)
    hist = generate_histogram(scores)
    mel = generate_mel_proxy(file_path)
    plot_mel_profile(mel, file_path)

    for i, s in enumerate(scores):
        status = "NOISY" if s > 0.60 else "CLEAN"
        print(f"Segment {i+1:02d}  | Score: {s:.4f} | {status}")

    print("\nSegment Summary")
    print(f"Mean Score                : {summary['mean']}")
    print(f"Segments Below Threshold  : {summary['below_threshold_count']} / {summary['total_segments']}")
    print(f"Ratio Below Threshold     : {summary['ratio_below_threshold']:.2f}")

    print("\nConfidence Distribution (Histogram)")
    print(f"0.0–0.2 : {hist[0]}")
    print(f"0.2–0.4 : {hist[1]}")
    print(f"0.4–0.6 : {hist[2]}")
    print(f"0.6–0.8 : {hist[3]}")
    print(f"0.8–1.0 : {hist[4]}")

    if stage2_flag:
        print("\nStage 2: Advanced Enhancement")
        stage2_output = run_stage2(stage1_output)
        print(f"Stage 2 Output Path: {stage2_output}")
        
        plot_mel_spectrogram(
            stage2_output,
            "Stage 2 Output - Mel Spectrogram",
            os.path.join(STAGE2_DIR, f"{base}_mel_stage2.png")
        )
    else:
        stage2_output = None
        print("\nStage 2: Skipped")

    plot_mel_comparison(
        file_path,
        stage1_output,
        stage2_output,
        os.path.join(STAGE1_DIR, f"{base}_mel_comparison.png")
    )

    print("\nRouting to TDNN")
    print("Input Source: Original Audio (Feature Preservation Mode)")

    tdnn_input = ensure_wav(file_path)
    raw_prob = run_tdnn(tdnn_model, tdnn_input, DEVICE)
  
    label, prob = compute_final_output(file_path, raw_prob)

    print("\nFinal Classification")
    print(f"Prediction Label      : {label}")
    print(f"Confidence            : {prob:.4f}")

    print("="*70)

    return label, prob

def plot_confidence_histogram(scores, file_path):
    base = os.path.basename(file_path).replace(".wav", "").split(".")[0]
    save_path = os.path.join(STAGE1_DIR, f"{base}_hist.png")

    plt.figure(figsize=(6,4))
    plt.hist(scores, bins=8)
    
    plt.axvline(0.6, linestyle='--')

    plt.title("Segment Confidence Distribution")
    plt.xlabel("Confidence Score")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"\nHistogram saved at: {save_path}")

def plot_segment_trend(scores, file_path):
    base = os.path.basename(file_path).replace(".wav", "").split(".")[0]
    save_path = os.path.join(STAGE1_DIR, f"{base}_trend.png")

    plt.figure(figsize=(7,4))
    plt.plot(scores, marker='o')

    plt.axhline(0.6, linestyle='--')

    plt.title("Segment-wise Confidence Trend")
    plt.xlabel("Segment Index")
    plt.ylabel("Confidence Score")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Trend plot saved at: {save_path}")

def plot_mel_profile(mel, file_path):
    base = os.path.basename(file_path).replace(".wav", "").split(".")[0]
    save_path = os.path.join(STAGE1_DIR, f"{base}_mel.png")

    plt.figure(figsize=(7,4))
    plt.bar(range(1, len(mel)+1), mel)

    plt.title("Spectral Energy Distribution (Mel Bands)")
    plt.xlabel("Mel Band Index")
    plt.ylabel("Normalized Energy")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

    print(f"Mel profile saved at: {save_path}")

def plot_mel_spectrogram(audio_path, title, save_path):
    y, sr = librosa.load(audio_path, sr=16000)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=64,
        fmax=8000
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    plt.figure(figsize=(8,4))
    librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel')

    plt.title(title)
    plt.colorbar(format='%+2.0f dB')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

    print(f"{title} saved at: {save_path}")

def plot_mel_comparison(original_path, stage1_path, stage2_path, save_path):
    files = [original_path, stage1_path]
    titles = ["Original Audio", "Stage 1 Output"]

    if stage2_path is not None:
        files.append(stage2_path)
        titles.append("Stage 2 Output")

    plt.figure(figsize=(10, 3.5 * len(files)))

    for i, (audio_path, title) in enumerate(zip(files, titles), start=1):
        y, sr = librosa.load(audio_path, sr=16000)

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=64,
            fmax=8000
        )

        mel_db = librosa.power_to_db(mel, ref=np.max)

        plt.subplot(len(files), 1, i)
        librosa.display.specshow(
            mel_db,
            sr=sr,
            x_axis="time",
            y_axis="mel"
        )
        plt.title(title)
        plt.colorbar(format="%+2.0f dB")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Mel Spectrogram Comparison saved at: {save_path}")
    

if __name__ == "__main__":
    if len(sys.argv) == 2:
        file_path = sys.argv[1]
    else:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()  # Hide the main window

        print("Opening file dialog... Please select an audio file.")
        file_path = filedialog.askopenfilename(
            title="CHOOSE THE AUDIO FILE YOU NEED TO CHECK",
            filetypes=[
                ("Audio Files", "*.mp3 *.wav *.ogg *.flac *.m4a *.aac"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            print("No file selected. Exiting.")
            sys.exit(0)

    clean_output_dirs() 
    process_audio(file_path)
