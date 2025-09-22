import torch
import torch.nn as nn

class CrossChannelAttention(nn.Module):
    def __init__(self, channels):
        super(CrossChannelAttention, self).__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.ln1 = nn.LayerNorm([channels, 7])
        self.ln2 = nn.LayerNorm([channels, 7])
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        x_perm = x.permute(0, 2, 1, 3).contiguous()
        avg_pool1 = torch.mean(x_perm, dim=1, keepdim=True)
        attn_weights1 = self.sigmoid(self.ln1(self.conv1(avg_pool1.squeeze(1))))
        attn_weights1 = attn_weights1.unsqueeze(1)
        out1 = x_perm * attn_weights1
        out1 = out1.permute(0, 2, 1, 3).contiguous()
        x_rot = x.permute(0, 3, 1, 2).contiguous()
        avg_pool2 = torch.mean(x_rot, dim=1, keepdim=True)
        attn_weights2 = self.sigmoid(self.ln2(self.conv2(avg_pool2.squeeze(1))))
        attn_weights2 = attn_weights2.unsqueeze(1)
        out2 = x_rot * attn_weights2
        out2 = out2.permute(0, 2, 3, 1).contiguous()
        return out1 + out2

class EfficientChannelAttention(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(EfficientChannelAttention, self).__init__()
        self.kernel_size = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + b) / gamma))
        self.kernel_size = self.kernel_size if self.kernel_size % 2 else self.kernel_size + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=self.kernel_size, padding=(self.kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.mean(x, dim=(2, 3), keepdim=True)
        y = y.squeeze(-1).squeeze(-1).unsqueeze(1)
        y = self.sigmoid(self.conv(y).squeeze(1)).unsqueeze(-1).unsqueeze(-1)
        return x * y.expand_as(x)
