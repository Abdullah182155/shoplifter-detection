import torch.nn as nn
import torch
from torchvision import models

class CNNEncoderPretrained(nn.Module):
    def __init__(self):
        super(CNNEncoderPretrained, self).__init__()
        resnet = models.resnet18(pretrained=True)
        # Remove last fully connected layer
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # (batch, 512, 1, 1)
        self.fc = nn.Linear(512, 256)

    def forward(self, x):
        x = self.feature_extractor(x)  # (batch, 512, 1, 1)
        x = x.view(x.size(0), -1)      # flatten to (batch, 512)
        x = self.fc(x)                 # (batch, 256)
        return x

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
        features = torch.stack(features, dim=1)  # (batch, seq_len, 256)
        out, _ = self.lstm(features)
        out = self.fc(out[:, -1, :])
        return out.squeeze(1)
