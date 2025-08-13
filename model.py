import torch.nn as nn
import torch

class CNNEncoder(nn.Module):
    def __init__(self):
        super(CNNEncoder, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 56 * 56, 256)

    def forward(self, x):
        x = self.cnn(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x  # (batch, 256)

class CNN_LSTM(nn.Module):
    def __init__(self, cnn_encoder, hidden_size=128):
        super(CNN_LSTM, self).__init__()
        self.cnn = cnn_encoder
        self.lstm = nn.LSTM(input_size=256, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x_seq):
        batch_size, seq_len, C, H, W = x_seq.shape
        features = []
        for t in range(seq_len):
            feat = self.cnn(x_seq[:, t])
            features.append(feat)
        features = torch.stack(features, dim=1)
        out, _ = self.lstm(features)
        out = self.fc(out[:, -1, :])
        return out.squeeze(1)
