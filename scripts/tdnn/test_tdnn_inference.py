import torch
from tdnn_model import TDNNFakeDetector
from tdnn_utils import run_tdnn

model = TDNNFakeDetector(n_mels=40)

# random weights for now (just to test flow)
prob = run_tdnn(model, "audio/input2.wav")

print("TDNN output probability:", prob)
