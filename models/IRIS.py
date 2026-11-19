# IRIS reconstruction network combining residual dense and attention blocks.

import torch
import torch.nn as nn

# Concatenate learned local features with the layer input.
class DenseLayer(nn.Module):
    def __init__(self, in_channel, growth_rate):
        super(DenseLayer, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channel, growth_rate, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return torch.cat([x, self.conv(x)], dim=1)

# Residual dense block for local feature extraction.
class RDB(nn.Module):
    def __init__(self, G0, G, C):
        super(RDB, self).__init__()
        layers = []
        for i in range(C):
            layers.append(DenseLayer(G0 + i * G, G))
        self.layers = nn.Sequential(*layers)
        self.LFF = nn.Conv2d(G0 + C * G, G0, kernel_size=1)

    def forward(self, x):
        return x + self.LFF(self.layers(x))

# Reweight feature channels using global pooled context.
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))

# Apply channel-wise attention without spatial patch reduction.
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4):
        super(TransformerBlock, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x):
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv_dwconv(self.qkv(x_norm))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, c // self.num_heads, h * w)
        k = k.view(b, self.num_heads, c // self.num_heads, h * w)
        v = v.view(b, self.num_heads, c // self.num_heads, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = out.view(b, c, h, w)
        out = self.project_out(out)
        return x + out

# Fuse local residual-dense and global attention features.
class HybridBlock(nn.Module):
    def __init__(self, channels, growth_rate=32, num_layers=4):
        super(HybridBlock, self).__init__()
        self.rdb = RDB(G0=channels, G=growth_rate, C=num_layers)
        self.trans = TransformerBlock(dim=channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            ChannelAttention(channels)
        )

    def forward(self, x):
        out_rdb = self.rdb(x)
        out_trans = self.trans(x)
        out = self.fuse(torch.cat([out_rdb, out_trans], dim=1))
        return x + out

# Combine stacked hybrid blocks with global residual feature fusion.
class IRIS(nn.Module):
    def __init__(self, num_channels=1, num_features=64, growth_rate=32, num_layers=4, num_blocks=6):
        super(IRIS, self).__init__()
        self.D = num_blocks
        self.G0 = num_features

        self.sfe1 = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1)
        self.sfe2 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            HybridBlock(channels=num_features, growth_rate=growth_rate, num_layers=num_layers)
            for _ in range(self.D)
        ])

        self.gff = nn.Sequential(
            nn.Conv2d(self.G0 * self.D, self.G0, kernel_size=1),
            nn.Conv2d(self.G0, self.G0, kernel_size=3, padding=1)
        )

        self.final_conv = nn.Conv2d(self.G0, num_channels, kernel_size=3, padding=1)

    def forward(self, x):
        f_1 = self.sfe1(x)
        out = self.sfe2(f_1)

        block_outs = []
        for block in self.blocks:
            out = block(out)
            block_outs.append(out)

        out_cat = torch.cat(block_outs, dim=1)
        # Restore the shallow features through the global residual connection.
        out = self.gff(out_cat) + f_1
        return self.final_conv(out)
