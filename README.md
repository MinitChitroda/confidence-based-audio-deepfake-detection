
> **A Multi-Stage Framework for Robust Audio Deepfake Detection in Noisy Real-World Environments**

This project presents a robust **Audio Deepfake Detection** framework that combines **adaptive confidence-based denoising**, **hybrid acoustic feature extraction**, and an **ECAPA-TDNN classifier** to accurately distinguish between genuine and AI-generated speech. Unlike conventional approaches that perform expensive denoising on every audio sample, the proposed framework intelligently decides whether additional enhancement is required, significantly reducing computational cost while maintaining high detection performance.

---

## 🚀 Demo

> **Live Demo:** *https://huggingface.co/spaces/Ashavadi/Deepfake-Audio-Detection*


---

## ✨ Features

* 🎯 Confidence-based adaptive denoising
* 🔊 Two-stage cascading speech enhancement
* 🧠 ECAPA-TDNN based deepfake classifier
* 📊 Hybrid feature extraction using MFCC, Mel Spectrogram and TECC
* ⚡ 43% reduction in average inference time
* 🌍 Robust against noisy real-world audio
* 💻 Interactive Gradio web interface
* 📈 High detection accuracy with low Equal Error Rate (EER)

---

# 🏗️ Proposed Architecture

The framework follows a confidence-driven multi-stage pipeline. Incoming noisy audio is first processed using a lightweight denoising module. A confidence classifier then determines whether the enhanced audio is sufficiently clean or requires deeper enhancement using SPP-DeepFilterNet. The cleaned audio is transformed into multiple acoustic representations before being classified by an ECAPA-TDNN model.

<p align="center">
<img src="architecture.png" width="950">
</p>

<p align="center">
<b>Figure.</b> Confidence-Based Cascading Denoising Framework for Audio Deepfake Detection.
</p>

---

# ⚙️ Workflow

```
Input Audio
      │
      ▼
Lightweight Denoising
      │
      ▼
Confidence Classifier
      │
 ┌────┴────┐
 │         │
High     Low
Conf.    Conf.
 │         │
 ▼         ▼
 Skip   DeepFilterNet
 │         │
 └────┬────┘
      ▼
Feature Extraction
(MFCC + Spectrogram + TECC)
      │
      ▼
ECAPA-TDNN
      │
      ▼
REAL / FAKE
```

---

# 🧠 Model Overview

The proposed framework consists of four major components:

### Stage 1 — Lightweight Denoising

A lightweight RNNoise-inspired denoiser removes stationary background noise while preserving speech information.

### Stage 2 — Confidence-Based Routing

A Tiny CNN estimates the confidence score of the denoised audio. High-confidence samples bypass further processing, while difficult samples are routed to a deep speech enhancement model.

### Stage 3 — Deep Speech Enhancement

SPP-DeepFilterNet performs additional denoising on low-confidence samples by removing complex and non-stationary noise.

### Stage 4 — Audio Deepfake Classification

The cleaned audio is converted into multiple complementary feature representations:

* MFCC
* Mel Spectrogram
* TECC (Teager Energy Cepstral Coefficients)

The extracted features are then classified using **ECAPA-TDNN** to determine whether the audio is **Real** or **Fake**.

---

# 📊 Performance

| Metric                           |     Value |
| -------------------------------- | --------: |
| Accuracy                         | **94.7%** |
| F1 Score                         | **93.4%** |
| Equal Error Rate (EER)           | **2.31%** |
| AUC                              | **0.982** |
| Average Inference Time Reduction |   **43%** |

---

## Noise Robustness

|   SNR | Accuracy |
| ----: | -------: |
|  0 dB |    88.2% |
|  5 dB |    91.5% |
| 10 dB |    93.8% |
| 15 dB |    94.5% |
| 20 dB |    94.7% |

---

# 📂 Repository Structure

```text
.
├── app.py                     # Gradio web dashboard application
├── requirements.txt           # Python package dependencies
├── tdnn_fake_detector.pt      # Pre-trained ECAPA-TDNN classifier weights
├── architecture.png           # Proposed system architecture
├── audio/                     # Sample real and fake audio files
│   ├── real/
│   └── fake/
└── scripts/
    ├── final/
    │   └── demo_pipeline.py   # Main inference pipeline
    ├── tdnn/
    │   ├── tdnn_model.py      # ECAPA-TDNN implementation
    │   ├── tdnn_utils.py      # Feature extraction utilities
    │   └── train_tdnn.py      # Model training script
    └── utils/
        ├── audio_utils.py
        ├── metrics.py
        └── helpers.py
```

---

# 📚 Datasets

The model is trained and evaluated on publicly available benchmark datasets for audio deepfake detection.

### SceneFake (Primary Training Dataset)

* **58,774** audio samples
* **11,407 Real** recordings
* **47,367 Fake** recordings
* 16 kHz WAV audio
* Approximately 10-second clips
* Covers multiple real-world acoustic environments
* Evaluated across SNR levels ranging from **0 dB to 20 dB**

---

# 🛠️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/audio-deepfake-detection.git
cd audio-deepfake-detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Usage

Launch the Gradio web application

```bash
python app.py
```

The application opens a browser-based interface where users can upload an audio file and receive a prediction indicating whether the recording is **Real** or **Fake**.

---

# 💻 Technology Stack

* Python
* PyTorch
* Gradio
* Librosa
* NumPy
* Scikit-learn
* ECAPA-TDNN
* RNNoise
* SPP-DeepFilterNet

---

# 🎯 Applications

* Audio Deepfake Detection
* Voice Authentication
* Digital Forensics
* Banking & Financial Fraud Detection
* Call Center Security
* Media Verification
* Fake News Detection
* Cybersecurity


---
# 📄 License

This repository is intended for academic and research purposes. Please cite the associated research work if you use this project in your own research.

---

## ⭐ If you found this project useful, consider giving it a star!
