---
title: Deepfake Audio Detection
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
---



# Audio Deepfake Detection & Cascading Denoising Pipeline



A software suite for robust audio deepfake classification under noisy real-world conditions, featuring an adaptive two-stage denoising preprocess block and a deep ECAPA-TDNN classification network.

---

## 🚀 Features

* **Adaptive Denoising Cascade**: Automatically routes incoming audio through a lightweight denoiser (RNNoise) and a deep denoiser (DeepFilterNet) depending on a computed signal quality confidence score.
* **Feature Extraction**: Combines traditional spectral envelopes (MFCC), visual energy matrices (Spectrogram), and non-linear energy modulations (Teager Energy Cepstral Coefficients - TECC).
* **Robust Classification**: Employs an ECAPA-TDNN backbone trained on noisy scene audio to distinguish authentic human speech from AI-generated clones.
* **Dual Interface**:
  * Interactive web dashboard (Gradio) for visual segment-wise analysis.
  * Graphical CLI script (with automatic file dialog selection) for immediate local prediction.

---

## 🚀 System Architecture

Below is the overall architecture flowchart of the system:

![System Architecture](architecture.png)

1. **Input**: Accepts raw audio files (`.wav` or `.mp3`).
2. **Preprocessing**:
   * **Stage 1 (RNNoise)**: Removes stationary background noise.
   * **Confidence Classifier**: Estimates noise levels and decides whether to bypass Stage 2 or apply **Stage 2 (DeepFilterNet)** for complex, non-stationary noise.
3. **Features & Model**: Extracts MFCC, Spectrogram, and TECC embeddings, and routes them to the **ECAPA-TDNN Classifier** for final evaluation.

---

## 📂 Project Structure

```text
├── app.py                     # Gradio web dashboard application
├── requirements.txt           # Python package dependencies
├── tdnn_fake_detector.pt      # Pre-trained ECAPA-TDNN classifier weights
├── audio/                     # Local test datasets (real/fakes splits)
└── scripts/                   # Core implementation scripts
    ├── final/
    │   └── demo_pipeline.py   # Main pipeline CLI script with file selector GUI
    ├── tdnn/
    │   ├── tdnn_model.py      # ECAPA-TDNN model class implementation
    │   ├── tdnn_utils.py      # Spectrogram utilities and feature extraction
    │   └── train_tdnn.py      # PyTorch training loop
    └── utils/                 # Audio helper utilities and metric calculations
```

---

## 💻 Quick Start

### 1. Installation
Install the necessary package dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Web Dashboard
Start the local Gradio dashboard:
```bash
python app.py
```
Open `http://127.0.0.1:7860` in your web browser.

### 3. Run the CLI Demo Pipeline
Execute the command-line analysis script (will open a file dialog box to choose a file):
```bash
python scripts/final/demo_pipeline.py
```

---

## 🏋️ Training the Classifier

To train the classifier on a custom dataset:
1. Compile your metadata into an Excel sheet named `SceneFake_Metadata.xlsx` containing the `file_path` and `label` (either `"fake"` or `"real"`).
2. Configure the metadata path in `scripts/tdnn/train_tdnn.py` and run:
   ```bash
   python scripts/tdnn/train_tdnn.py
   ```

---

## 📊 Training Dataset (SceneFake)

The classification model is trained and evaluated on the **SceneFake Dataset**, which is specifically designed to benchmark audio deepfake detection robustness under varying environmental background noise.

### Dataset Specifications:
* **Audio Format**: 16-bit WAV format, mono channel, resampled to **16 kHz**.
* **Clip Duration**: Fixed **10-second** audio clips.
* **Signal-to-Noise Ratio (SNR)**: Ranges from **$0\text{ dB}$ to $20\text{ dB}$** (including $0\text{ dB}$, $5\text{ dB}$, $10\text{ dB}$, $15\text{ dB}$, $20\text{ dB}$, and Clean conditions).
* **Generation Method**: Synthetic samples are generated using enhancement algorithms (such as FullSubNet, MMSE, Wiener filtering, and Spectral Subtraction) mixed with environment scenes to keep speech content intact while overlaying ambient distortions.

### Split Statistics:
| Split | Real Samples | Fake Samples | Total Samples |
| :--- | :--- | :--- | :--- |
| **Train** | 2,525 | 10,660 | 13,185 |
| **Dev** (Validation) | 2,548 | 10,295 | 12,843 |
| **Eval** (Test) | 6,334 | 26,412 | 32,746 |
| **Total** | **11,407** | **47,367** | **58,774** |

### Acoustic Environments:
* **Training Scenes**: Airport, bus, park, public square, and metro station.
* **Evaluation Scenes (Unseen)**: Metro, pedestrian street, street with traffic, and tram.
