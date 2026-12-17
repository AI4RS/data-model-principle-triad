"""Segmentation models for the worked example: a small U-Net and a ViT (ImageNet-21k AugReg weights) with a
progressive-upsampling decoder. Both take VV and VH (2 channels) and return one water logit per pixel."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                       nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class UNet(nn.Module):
    def __init__(s, ch=(16, 32, 64, 128)):
        super().__init__()
        s.e = nn.ModuleList([block(2, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])
        s.d = nn.ModuleList([block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1))])
        s.out = nn.Conv2d(ch[0], 1, 1)
    def forward(s, x):
        skips = []
        for i, b in enumerate(s.e):
            x = b(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        for j, b in enumerate(s.d):
            sk = skips[-2 - j]; x = F.interpolate(x, size=sk.shape[-2:], mode='bilinear', align_corners=False)
            x = b(torch.cat([x, sk], 1))
        return s.out(x)[:, 0]

class ViTSeg(nn.Module):
    """ViT encoder (patch 16) + four conv/2x-upsampling stages back to full resolution (as in SETR-PUP)."""
    def __init__(s, size='S', weights=None):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer, _load_weights
        dim, depth, heads = {'Ti': (192, 12, 3), 'S': (384, 12, 6)}[size]
        s.vit = VisionTransformer(img_size=256, patch_size=16, in_chans=2, embed_dim=dim, depth=depth, num_heads=heads,
                                  num_classes=0, global_pool='', dynamic_img_size=True)
        if weights: _load_weights(s.vit, weights)   # adapts the RGB patch filters to 2 channels and resizes position embeddings
        chans = [dim, 128, 64, 32, 16]
        s.dec = nn.ModuleList([nn.Sequential(nn.Conv2d(chans[i], chans[i + 1], 3, padding=1), nn.BatchNorm2d(chans[i + 1]),
                                             nn.ReLU(inplace=True)) for i in range(4)])
        s.out = nn.Conv2d(16, 1, 1)
    def forward(s, x):
        B, _, H, W = x.shape
        t = s.vit.forward_features(x)[:, s.vit.num_prefix_tokens:]
        x = t.transpose(1, 2).reshape(B, -1, H // 16, W // 16)
        for d in s.dec:
            x = F.interpolate(d(x), scale_factor=2, mode='bilinear', align_corners=False)
        return s.out(x)[:, 0]
