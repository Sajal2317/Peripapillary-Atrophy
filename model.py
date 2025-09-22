import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from sfdcm import CrossSpatialAttention, SpatialAttention
from ccic import CrossChannelAttention, EfficientChannelAttention

class SelfAdaptiveAttention(nn.Module):
    def __init__(self, channels):
        super(SelfAdaptiveAttention, self).__init__()

        self.module1 = nn.Sequential(
            CrossChannelAttention(channels),
            EfficientChannelAttention(channels)
        )
        self.module2 = nn.Sequential(
            CrossSpatialAttention(channels),
            SpatialAttention()
        )
        self.gate_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  
            nn.Flatten(),
            nn.Linear(channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        gate_value = self.gate_fc(x).view(-1, 1, 1, 1)
        out1 = self.module1(x)
        out2 = self.module2(x)
        out = gate_value * out1 + (1 - gate_value) * out2
        return out

class DenseNet121Attention(nn.Module):
    def __init__(self, num_classes=1):
        super(DenseNet121Attention, self).__init__()
        self.densenet = models.densenet121(pretrained=True)
        self.features = self.densenet.features
        self.num_features = 1024
        self.self_adaptive_attention = SelfAdaptiveAttention(self.num_features)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(self.num_features, num_classes)

    def forward(self, x):
        features = self.features(x)
        attention_features = self.self_adaptive_attention(features)
        gap = F.adaptive_avg_pool2d(attention_features, (1, 1)).view(x.size(0), -1)
        out = self.fc(self.dropout(gap))
        return out
