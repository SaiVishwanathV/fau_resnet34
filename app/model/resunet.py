"""ResNet34-UNet in plain PyTorch (no torchvision needed at inference).

Layer names match torchvision's resnet34, so ImageNet weights can be loaded into the encoder
during training; the saved state_dict then runs anywhere with just `torch`.
Input: (B, 1, 256, 256) in 0..1.  Output: (B, 4, 256, 256) logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


def make_layer(cin, cout, n, stride):
    return nn.Sequential(BasicBlock(cin, cout, stride), *[BasicBlock(cout, cout) for _ in range(n - 1)])


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResNet34UNet(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        # encoder (same attribute names as torchvision.models.resnet34)
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = make_layer(64, 64, 3, 1)
        self.layer2 = make_layer(64, 128, 4, 2)
        self.layer3 = make_layer(128, 256, 6, 2)
        self.layer4 = make_layer(256, 512, 3, 2)
        self.register_buffer("mean", torch.tensor(0.449).view(1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(0.226).view(1, 1, 1, 1))
        # decoder
        self.d4 = ConvBlock(512 + 256, 256)
        self.d3 = ConvBlock(256 + 128, 128)
        self.d2 = ConvBlock(128 + 64, 64)
        self.d1 = ConvBlock(64 + 64, 32)
        self.d0 = ConvBlock(32 + 1, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    @staticmethod
    def _up(a, ref):
        return F.interpolate(a, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        z = ((x - self.mean) / self.std).expand(-1, 3, -1, -1)
        f0 = self.relu(self.bn1(self.conv1(z)))      # 128x128, 64 ch
        f1 = self.layer1(self.maxpool(f0))           # 64x64,  64 ch
        f2 = self.layer2(f1)                         # 32x32, 128 ch
        f3 = self.layer3(f2)                         # 16x16, 256 ch
        f4 = self.layer4(f3)                         # 8x8,   512 ch
        y = self.d4(torch.cat([self._up(f4, f3), f3], 1))
        y = self.d3(torch.cat([self._up(y, f2), f2], 1))
        y = self.d2(torch.cat([self._up(y, f1), f1], 1))
        y = self.d1(torch.cat([self._up(y, f0), f0], 1))
        y = self.d0(torch.cat([self._up(y, x), x], 1))
        return self.head(y)


if __name__ == "__main__":
    m = ResNet34UNet()
    print(tuple(m(torch.rand(2, 1, 256, 256)).shape), f"{sum(p.numel() for p in m.parameters())/1e6:.1f} M params")
