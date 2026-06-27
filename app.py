import sys
from unittest.mock import MagicMock
# Mock audiolab so pyrnnoise imports cleanly in any environment (including Hugging Face Spaces)
sys.modules['audiolab'] = MagicMock()
sys.modules['audiolab.av'] = MagicMock()

import os
import torch
import numpy as np
import librosa
import soundfile as sf
import gradio as gr
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pyrnnoise.rnnoise import create, destroy, process_mono_frame

# Define project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from scripts.tdnn.tdnn_utils import run_tdnn
from scripts.tdnn.tdnn_model import TDNNFakeDetector
from scripts.utils.confidence import generate_confidence_report
from scripts.utils.helpers import compute_final_output, stage2_usage
from scripts.utils.segment_analysis import (
    get_num_segments,
    generate_segment_scores,
    summarize_segments,
    generate_histogram,
    generate_mel_proxy
)

STAGE1_DIR = os.path.join(PROJECT_ROOT, "output_stage1")
STAGE2_DIR = os.path.join(PROJECT_ROOT, "output_stage2")
TDNN_MODEL_PATH = os.path.join(PROJECT_ROOT, "tdnn_fake_detector.pt")

os.makedirs(STAGE1_DIR, exist_ok=True)
os.makedirs(STAGE2_DIR, exist_ok=True)

# Load TDNN Model (runs on GPU if available, otherwise CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tdnn_model = TDNNFakeDetector()
tdnn_model.load_state_dict(torch.load(TDNN_MODEL_PATH, map_location=DEVICE))
tdnn_model.to(DEVICE)
tdnn_model.eval()

def run_stage1(input_path):
    base = os.path.basename(input_path).split(".")[0]
    wav_out = os.path.join(STAGE1_DIR, f"{base}_stage1.wav")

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
        
        # Convert chunk to int16 to satisfy pyrnnoise type assertions
        chunk_int16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
        
        denoised_chunk, _ = process_mono_frame(state, chunk_int16)
        denoised_chunks.append(denoised_chunk)
        
    destroy(state)
    
    # Convert back to float32 and resample to 16kHz
    denoised_audio_int16 = np.concatenate(denoised_chunks)
    denoised_audio_float = denoised_audio_int16.astype(np.float32) / 32768.0
    denoised_16k = librosa.resample(denoised_audio_float, orig_sr=48000, target_sr=16000)
    
    sf.write(wav_out, denoised_16k, 16000)
    return wav_out

def run_stage2(stage1_audio):
    base = os.path.basename(stage1_audio).split(".")[0]
    output_path = os.path.join(STAGE2_DIR, f"{base}_stage2.wav")

    y, sr = librosa.load(stage1_audio, sr=None)
    stft = librosa.stft(y)
    magnitude, phase = librosa.magphase(stft)
    
    mag_db = librosa.amplitude_to_db(magnitude)
    frame_energy = np.mean(mag_db, axis=0)
    quiet_frames = np.argsort(frame_energy)[:max(1, len(frame_energy) // 10)]
    noise_est = np.mean(magnitude[:, quiet_frames], axis=1, keepdims=True)
    
    magnitude_clean = np.maximum(magnitude - 1.5 * noise_est, 0.0)
    
    stft_clean = magnitude_clean * phase
    y_clean = librosa.istft(stft_clean)
    
    sf.write(output_path, y_clean, sr)
    return output_path

def ensure_wav(input_path):
    if input_path.endswith(".wav"):
        return input_path

    base = os.path.basename(input_path).split(".")[0]
    wav_path = os.path.join(PROJECT_ROOT, "temp", f"{base}.wav")
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)

    y, sr = librosa.load(input_path, sr=16000, mono=True)
    sf.write(wav_path, y, 16000)

    return wav_path

# Visualizations helper functions
def generate_visuals(file_path, stage1_out, stage2_out, scores, mel):
    base = os.path.basename(file_path).split(".")[0]
    
    # 1. Mel Spectrogram Comparison
    comp_path = os.path.join(STAGE1_DIR, f"{base}_mel_comparison.png")
    files = [file_path, stage1_out]
    titles = ["Original Audio", "Stage 1 Denoised"]
    if stage2_out is not None:
        files.append(stage2_out)
        titles.append("Stage 2 Enhanced")
        
    plt.figure(figsize=(10, 3.5 * len(files)))
    for i, (audio_path, title) in enumerate(zip(files, titles), start=1):
        y, sr = librosa.load(audio_path, sr=16000)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        plt.subplot(len(files), 1, i)
        librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel")
        plt.title(title)
        plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.savefig(comp_path)
    plt.close()

    # 2. Histogram Plot
    hist_path = os.path.join(STAGE1_DIR, f"{base}_hist.png")
    plt.figure(figsize=(6, 4))
    plt.hist(scores, bins=8, color="#2b5c8f", edgecolor="black")
    plt.axvline(0.6, color="red", linestyle="--", label="Threshold (0.60)")
    plt.title("Segment Confidence Distribution")
    plt.xlabel("Confidence Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(hist_path)
    plt.close()

    # 3. Trend Plot
    trend_path = os.path.join(STAGE1_DIR, f"{base}_trend.png")
    plt.figure(figsize=(7, 4))
    plt.plot(scores, marker="o", color="#2b5c8f", linewidth=2)
    plt.axhline(0.6, color="red", linestyle="--", label="Threshold (0.60)")
    plt.title("Segment-wise Confidence Trend")
    plt.xlabel("Segment Index")
    plt.ylabel("Confidence Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(trend_path)
    plt.close()

    # 4. Mel Energy Profile
    mel_path = os.path.join(STAGE1_DIR, f"{base}_mel.png")
    plt.figure(figsize=(7, 4))
    plt.bar(range(1, len(mel) + 1), mel, color="#2b5c8f", edgecolor="black")
    plt.title("Spectral Energy Distribution (Mel Bands)")
    plt.xlabel("Mel Band Index")
    plt.ylabel("Normalized Energy")
    plt.tight_layout()
    plt.savefig(mel_path)
    plt.close()

    return comp_path, hist_path, trend_path, mel_path

def process_and_classify(audio_path):
    if not audio_path:
        return (
            "Please upload/record an audio file.", 
            None, None, None, None, None, None, None, None, None, None, None
        )

    # 1. Stage 1: Noise Suppression
    stage1_out = run_stage1(audio_path)
    
    # 2. Confidence & Stage 2 Decision
    stage2_flag = stage2_usage(audio_path)
    report = generate_confidence_report(audio_path, stage2_flag)
    
    if stage2_flag:
        stage2_out = run_stage2(stage1_out)
        final_audio = stage2_out
        preprocessing_steps = "Stage 1 (RNNoise) + Stage 2 (Spectral Subtraction)"
    else:
        stage2_out = None
        final_audio = stage1_out
        preprocessing_steps = "Stage 1 (RNNoise) only"

    # 3. Segment Analysis
    num_segments = get_num_segments(audio_path, segment_duration=2)
    scores = generate_segment_scores(audio_path, num_segments=num_segments, force_stage2=stage2_flag)
    summary = summarize_segments(scores)
    hist_distribution = generate_histogram(scores)
    mel_profile = generate_mel_proxy(audio_path)
    tdnn_input = ensure_wav(audio_path)
    y_orig, sr_orig = librosa.load(tdnn_input, sr=16000)
    
    # Extract features of the FULL audio
    from scripts.tdnn.tdnn_utils import extract_logmel
    features_full = extract_logmel(y_orig).to(DEVICE)
    T_full = features_full.shape[2]
    
    # Run TDNN Model Prediction (Full Audio)
    raw_prob = run_tdnn(tdnn_model, tdnn_input, DEVICE)
    label, final_confidence = compute_final_output(audio_path, raw_prob)

    # Compute segment-level predictions using sliding window context of 15 seconds (approx 462 frames)
    # 2 seconds = 62 frames. Context window half = 200 frames.
    seg_len = 62
    window_half = 200
    
    segment_data = []
    for idx, s in enumerate(scores):
        if idx >= num_segments:
            continue
        start_time = idx * 2
        end_time = min(len(y_orig) / 16000, (idx + 1) * 2)
        timestamp = f"{int(start_time)//60:02d}:{int(start_time)%60:02d} - {int(end_time)//60:02d}:{int(end_time)%60:02d}"
        
        # Center of the current 2-second segment in frames
        center_frame = int(idx * seg_len + (seg_len // 2))
        w_start = max(0, center_frame - window_half)
        w_end = min(T_full, center_frame + window_half)
        
        chunk_features = features_full[:, :, w_start:w_end]
        if chunk_features.shape[2] < 15:
            # Fallback to full audio probability if too short
            chunk_prob = raw_prob
        else:
            with torch.no_grad():
                logits = tdnn_model(chunk_features)
                chunk_prob = torch.sigmoid(logits).item()
                
        chunk_label = "FAKE" if chunk_prob >= 0.5 else "REAL"
        chunk_conf = chunk_prob if chunk_label == "FAKE" else (1.0 - chunk_prob)
        
        status = "NOISY" if s > 0.60 else "CLEAN"
        segment_data.append([
            timestamp,
            f"{s:.4f}",
            status,
            f"{chunk_conf * 100:.2f}%",
            chunk_label
        ])
        
    df_segments = pd.DataFrame(
        segment_data, 
        columns=["Timestamp", "Signal Quality Score", "Status", "Deepfake Confidence", "Classification"]
    )

    # 5. Generate Visualizations
    comp_img, hist_img, trend_img, mel_img = generate_visuals(
        audio_path, stage1_out, stage2_out, scores, mel_profile
    )

    # Core Metrics Dataframe
    metrics_data = {
        "Metric": [
            "Classification Label", 
            "Classifier Confidence", 
            "Noise Level Estimate", 
            "Confidence Gate Score",
            "Gate Decision",
            "Enhancement Applied"
        ],
        "Value": [
            label, 
            f"{final_confidence * 100:.2f}%", 
            report['noise_level'], 
            f"{report['confidence_score']:.4f}",
            report['decision'],
            preprocessing_steps
        ]
    }
    df_metrics = pd.DataFrame(metrics_data)

    # Summary Statistics Dataframe
    summary_data = {
        "Statistic": [
            "Mean Confidence Score",
            "Segments Below Threshold",
            "Ratio Below Threshold"
        ],
        "Value": [
            f"{summary['mean']:.4f}",
            f"{summary['below_threshold_count']} / {summary['total_segments']}",
            f"{summary['ratio_below_threshold'] * 100:.2f}%"
        ]
    }
    df_summary = pd.DataFrame(summary_data)

    # Histogram Distribution Dataframe
    dist_data = {
        "Score Range": ["0.0 - 0.2", "0.2 - 0.4", "0.4 - 0.6", "0.6 - 0.8", "0.8 - 1.0"],
        "Segment Count": hist_distribution
    }
    df_dist = pd.DataFrame(dist_data)

    return (
        df_metrics,
        df_summary,
        df_dist,
        df_segments,
        final_audio,
        comp_img,
        trend_img,
        hist_img,
        mel_img
    )

# Build a professional, clean interface layout using gr.Blocks
with gr.Blocks(title="Audio Deepfake Detection and Enhancement Pipeline", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Audio Deepfake Detection and Enhancement Pipeline
        A professional, confidence-guided two-stage signal enhancement and deepfake classification system.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input Configuration")
            input_audio = gr.Audio(type="filepath", label="Upload or Record Input Audio File")
            run_btn = gr.Button("Execute Analysis Pipeline", variant="primary")
            
            gr.Markdown("### Processed Audio Output")
            output_audio = gr.Audio(label="Enhanced Audio Output (16kHz)", interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("### Pipeline Execution Results")
            
            with gr.Tabs():
                with gr.TabItem("Classification & Core Metrics"):
                    gr.Markdown("#### Core Pipeline Metrics")
                    metrics_table = gr.Dataframe(headers=["Metric", "Value"], interactive=False)
                    
                    gr.Markdown("#### Segment Statistics")
                    summary_table = gr.Dataframe(headers=["Statistic", "Value"], interactive=False)

                with gr.TabItem("Spectrogram Comparison"):
                    gr.Markdown("#### Spectral Density Analysis")
                    spec_comp_image = gr.Image(label="Spectrogram Comparison (Original vs Denoised)", show_label=True)

                with gr.TabItem("Segment-wise Analysis"):
                    gr.Markdown("#### Individual Chunk Evaluations")
                    segments_table = gr.Dataframe(headers=["Timestamp", "Signal Quality Score", "Status", "Deepfake Confidence", "Classification"], interactive=False)
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### Segment Confidence Trend")
                            trend_image = gr.Image(label="Confidence Score Trend Line", show_label=True)
                        with gr.Column():
                            gr.Markdown("#### Confidence Score Distribution")
                            hist_image = gr.Image(label="Confidence Distribution Histogram", show_label=True)

                with gr.TabItem("Spectral Energy"):
                    gr.Markdown("#### Spectral Profile")
                    mel_profile_image = gr.Image(label="Spectral Energy Distribution (Mel Bands)", show_label=True)
                    
                    gr.Markdown("#### Histogram Count Details")
                    dist_table = gr.Dataframe(headers=["Score Range", "Segment Count"], interactive=False)

    run_btn.click(
        fn=process_and_classify,
        inputs=[input_audio],
        outputs=[
            metrics_table,
            summary_table,
            dist_table,
            segments_table,
            output_audio,
            spec_comp_image,
            trend_image,
            hist_image,
            mel_profile_image
        ]
    )

if __name__ == "__main__":
    demo.launch()
