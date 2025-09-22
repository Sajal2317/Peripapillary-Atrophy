import torch
import torch.nn as nn

class CrossSpatialAttention(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super(CrossSpatialAttention, self).__init__()
        self.conv_h = nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(kernel_size // 2, 0), bias=False)
        self.conv_w = nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, kernel_size // 2), bias=False)
        self.ln_h = nn.LayerNorm([channels, 1, kernel_size])
        self.ln_w = nn.LayerNorm([channels, kernel_size, 1])
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool_h = torch.mean(x, dim=2, keepdim=True)
        attn_weights_h = self.sigmoid(self.ln_h(self.conv_h(avg_pool_h)))
        out_h = x * attn_weights_h

        avg_pool_w = torch.mean(x, dim=3, keepdim=True)
        attn_weights_w = self.sigmoid(self.ln_w(self.conv_w(avg_pool_w)))
        out_w = x * attn_weights_w
        return out_h + out_w

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        attn_map = torch.cat([avg_pool, max_pool], dim=1)
        attn_weights = self.sigmoid(self.conv(attn_map))
        return x * attn_weights
