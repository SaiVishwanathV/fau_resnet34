import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CCA(nn.Module):
    """Cross-Channel Attention: GAP -> 1x1 (C->C/16) -> ReLU -> 1x1 (C/16->C) -> sigmoid -> scale."""
    def __init__(self, c, r=16):
        super().__init__()
        m = max(c // r, 1)
        self.fc = nn.Sequential(nn.Conv2d(c, m, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(m, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(F.adaptive_avg_pool2d(x, 1))


class SAM(nn.Module):
    """Spatial attention (CBAM-style): channel avg+max -> 7x7 conv -> sigmoid -> scale."""
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        a = x.mean(1, keepdim=True)
        m = x.amax(1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([a, m], 1)))


class MFF(nn.Module):
    """Multi-layer feature fusion: per-level 1x1 conv, resize to F1 size, softmax-weighted sum.
    Equivalent to weight -> resize -> concat -> 1x1 conv, but far cheaper in memory."""
    def __init__(self, chans=(32, 64, 128, 256), out=32):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(len(chans)))
        self.proj = nn.ModuleList([nn.Conv2d(c, out, 1) for c in chans])

    def forward(self, feats):
        w = torch.softmax(self.w, 0)
        size = feats[0].shape[-2:]
        fused = 0
        for i, f in enumerate(feats):
            y = self.proj[i](f)                      # 1x1 conv at native resolution
            if i > 0:
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            fused = fused + w[i].to(y.dtype) * y
        return fused

class FAUNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=4, base=32, use_cca=True, use_mff=True, use_sam=True):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]          # 32, 64, 128, 256
        self.use_mff = use_mff
        self.pool = nn.MaxPool2d(2)

        self.enc = nn.ModuleList()
        cin = in_ch
        for c in ch:
            self.enc.append(ConvBlock(cin, c))
            cin = c
        self.bott = ConvBlock(ch[-1], base * 16)           # 512

        self.cca = nn.ModuleList([CCA(c) if use_cca else nn.Identity() for c in ch])
        self.mff = MFF(ch, base) if use_mff else None

        self.up, self.dec, self.sam = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin = base * 16
        for i in reversed(range(4)):
            self.up.append(nn.ConvTranspose2d(cin, ch[i], 2, stride=2))
            extra = base if (use_mff and i == 0) else 0    # fused map joins the full-res decoder stage
            self.dec.append(ConvBlock(ch[i] * 2 + extra, ch[i]))
            self.sam.append(SAM() if use_sam else nn.Identity())
            cin = ch[i]
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        feats = []
        for blk in self.enc:
            x = blk(x)
            feats.append(x)
            x = self.pool(x)
        x = self.bott(x)

        skips = [self.cca[i](f) for i, f in enumerate(feats)]
        fused = self.mff(skips) if self.use_mff else None

        for j, i in enumerate(reversed(range(4))):
            x = self.up[j](x)
            parts = [x, skips[i]]
            if fused is not None and i == 0:
                parts.append(fused)
            x = self.sam[j](self.dec[j](torch.cat(parts, 1)))
        return self.head(x)


if __name__ == "__main__":
    configs = {
        "baseline": dict(use_cca=False, use_mff=False, use_sam=False),
        "+CCA": dict(use_cca=True, use_mff=False, use_sam=False),
        "+CCA+MFF": dict(use_cca=True, use_mff=True, use_sam=False),
        "full FAU-Net": dict(use_cca=True, use_mff=True, use_sam=True),
    }
    x = torch.randn(2, 1, 256, 256)
    for name, cfg in configs.items():
        m = FAUNet(**cfg)
        y = m(x)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"{name:14s} out={tuple(y.shape)}  params={n:.2f} M")
