"""FAU-ResNet34: the FAU-Net modules (CCA, MFF, SAM) on top of a pretrained ResNet34 encoder.

  encoder  : ResNet34 (ImageNet-pretrained, same layer names as torchvision)
  CCA      : channel attention on every skip connection (paper's cross-channel attention)
  MFF      : multi-level feature fusion of the four skips, injected at the 128x128 decoder stage
  SAM      : spatial attention after every decoder block
Input (B,1,256,256) in 0..1  ->  output (B,4,256,256) logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .resunet import ConvBlock, ResNet34UNet


class CCA(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        m = max(c // r, 1)
        self.fc = nn.Sequential(nn.Conv2d(c, m, 1), nn.ReLU(inplace=True), nn.Conv2d(m, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(F.adaptive_avg_pool2d(x, 1))


class SAM(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class MFF(nn.Module):
    def __init__(self, chans=(64, 64, 128, 256), out=32):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(len(chans)))
        self.proj = nn.ModuleList([nn.Conv2d(c, out, 1) for c in chans])

    def forward(self, feats):
        w = torch.softmax(self.w, 0)
        size = feats[0].shape[-2:]
        fused = 0
        for i, f in enumerate(feats):
            y = self.proj[i](f)
            if i > 0:
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            fused = fused + w[i].to(y.dtype) * y
        return fused


class FAUResNet34(ResNet34UNet):
    def __init__(self, n_classes=4):
        super().__init__(n_classes)                       # encoder + decoder blocks (d1 is replaced below)
        self.cca = nn.ModuleList([CCA(c) for c in (64, 64, 128, 256)])
        self.mff = MFF((64, 64, 128, 256), 32)
        self.d1 = ConvBlock(64 + 64 + 32, 32)             # skip + upsampled + fused map
        self.sam = nn.ModuleList([SAM() for _ in range(5)])

    def forward(self, x):
        z = ((x - self.mean) / self.std).expand(-1, 3, -1, -1)
        f0 = self.relu(self.bn1(self.conv1(z)))           # 128x128, 64
        f1 = self.layer1(self.maxpool(f0))                # 64x64,   64
        f2 = self.layer2(f1)                              # 32x32,  128
        f3 = self.layer3(f2)                              # 16x16,  256
        f4 = self.layer4(f3)                              # 8x8,    512
        s0, s1, s2, s3 = (self.cca[i](f) for i, f in enumerate((f0, f1, f2, f3)))
        fused = self.mff([s0, s1, s2, s3])                # 128x128, 32
        y = self.sam[0](self.d4(torch.cat([self._up(f4, s3), s3], 1)))
        y = self.sam[1](self.d3(torch.cat([self._up(y, s2), s2], 1)))
        y = self.sam[2](self.d2(torch.cat([self._up(y, s1), s1], 1)))
        y = self.sam[3](self.d1(torch.cat([self._up(y, s0), s0, fused], 1)))
        y = self.sam[4](self.d0(torch.cat([self._up(y, x), x], 1)))
        return self.head(y)


if __name__ == "__main__":
    m = FAUResNet34()
    print(tuple(m(torch.rand(2, 1, 256, 256)).shape), f"{sum(p.numel() for p in m.parameters())/1e6:.1f} M params")
