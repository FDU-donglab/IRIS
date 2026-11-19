# U-Net comparison model for image reconstruction.

import torch
from torch import nn
from torch.nn import functional as F

class Conv_Block(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Conv_Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU(),

            nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU(),
        )


    def forward(self, x):
        return self.layer(x)

class DownSample(nn.Module):
    def __init__(self, channel):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(channel, channel, 3, 2, 1, padding_mode='reflect', bias=False),
            nn.BatchNorm2d(channel),
            nn.LeakyReLU()
        )

    def forward(self, x):
        return self.layer(x)

class UpSample(nn.Module):
    def __init__(self, channel):
        super(UpSample, self).__init__()
        self.layer = nn.Conv2d(channel, channel//2, 1, 1)

    def forward(self, x, feature_map):
        up = F.interpolate(x, scale_factor=2, mode='nearest')
        out = self.layer(up)
        return torch.cat((out, feature_map), dim=1)

# Encoder-decoder baseline with multiscale skip connections.
class UNet(nn.Module):
    def __init__(self, channel = 1):
        super(UNet, self).__init__()
        self.conv1 = Conv_Block(channel, 64)
        self.down1 = DownSample(64)
        self.conv2 = Conv_Block(64, 128)
        self.down2 = DownSample(128)
        self.conv3 = Conv_Block(128, 256)
        self.down3 = DownSample(256)
        self.conv4 = Conv_Block(256, 512)
        self.down4 = DownSample(512)
        self.conv5 = Conv_Block(512, 1024)
        self.up1 = UpSample(1024)
        self.conv6 = Conv_Block(1024, 512)
        self.up2 = UpSample(512)
        self.conv7 = Conv_Block(512, 256)
        self.up3 = UpSample(256)
        self.conv8 = Conv_Block(256, 128)
        self.up4 = UpSample(128)
        self.conv9 = Conv_Block(128, 64)

        self.out = nn.Conv2d(64, channel, 3, 1, 1)
        self.Th = nn.Sigmoid()

    def forward(self, x):
        R1 = self.conv1(x)
        R2 = self.conv2(self.down1(R1))
        R3 = self.conv3(self.down2(R2))
        R4 = self.conv4(self.down3(R3))
        R5 = self.conv5(self.down4(R4))
        O1 = self.conv6(self.up1(R5, R4))
        O2 = self.conv7(self.up2(O1, R3))
        O3 = self.conv8(self.up3(O2, R2))
        O4 = self.conv9(self.up4(O3, R1))

        out = self.Th(self.out(O4))

        return out

if __name__ == '__main__':
    x = torch.randn(2, 3, 256, 256)
    net = UNet()
    print(net(x).shape)
