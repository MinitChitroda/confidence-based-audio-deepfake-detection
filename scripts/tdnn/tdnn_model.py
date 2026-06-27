import torch
import torch.nn as nn

class TDNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv1d(
            in_ch, out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding
        )
        self.act = nn.ReLU()
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        return self.bn(self.act(self.conv(x)))


class StatsPooling(nn.Module):
    def forward(self, x):
        # x: [B, C, T]
        mean = x.mean(dim=2)
        std = x.std(dim=2, unbiased=False)
        return torch.cat([mean, std], dim=1)  # [B, 2C]


class TDNNFakeDetector(nn.Module):
    """
    Input: log-mel features shaped [B, MELS, T]
    Output: logits shaped [B, 1]
    """
    def __init__(self, n_mels=40, hidden=256):
        super().__init__()

        self.tdnn = nn.Sequential(
            TDNNBlock(n_mels, hidden, kernel_size=5, dilation=1),
            TDNNBlock(hidden, hidden, kernel_size=3, dilation=2),
            TDNNBlock(hidden, hidden, kernel_size=3, dilation=3),
            TDNNBlock(hidden, hidden, kernel_size=1, dilation=1),
        )

        self.pool = StatsPooling()

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        # x: [B, MELS, T]
        x = self.tdnn(x)          # [B, hidden, T]
        x = self.pool(x)          # [B, hidden*2]
        return self.head(x)       # [B, 1]
