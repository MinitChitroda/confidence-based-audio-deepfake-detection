import torch
import torch.nn as nn
from tdnn_model import TDNNFakeDetector


x = torch.randn(2, 40, 200)   # batch=2, 40 mels, 200 time frames
m = TDNNFakeDetector(n_mels=40)
y = m(x)
print(y.shape)  # should be: torch.Size([2, 1])