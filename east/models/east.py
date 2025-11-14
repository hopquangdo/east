import math
from typing import List, Optional, Tuple, Union  

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class Conv(nn.Module):
    """Standard Conv + BN + ReLU block"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        dilation: Union[int, Tuple[int, int]] = 1,
        inplace: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2 if isinstance(kernel_size, int) else tuple(k // 2 for k in kernel_size)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class FeatureExtractor(nn.Module):
    """ResNet50-based Feature Extractor - matches original EAST merge branch"""

    def __init__(self, weights: Optional[str] = None):
        super().__init__()

        # Load pretrained ResNet50
        if weights is not None:
            print(f"Loading ResNet50 weights from: {weights}")
            backbone = resnet50(weights=None)
            state_dict = torch.load(weights, map_location="cpu")
            backbone.load_state_dict(state_dict)
        else:
            print("Using ImageNet pretrained ResNet50")
            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

        self.layer0 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool  # stride 4
        )
        self.layer1 = backbone.layer1  # stride 4 → 256
        self.layer2 = backbone.layer2  # stride 8 → 512
        self.layer3 = backbone.layer3  # stride 16 → 1024
        self.layer4 = backbone.layer4  # stride 32 → 2048

        # Reduce to EAST-compatible channels
        self.reduce1 = nn.Conv2d(256, 64, kernel_size=1)
        self.reduce2 = nn.Conv2d(512, 128, kernel_size=1)
        self.reduce3 = nn.Conv2d(1024, 256, kernel_size=1)
        self.reduce4 = nn.Conv2d(2048, 512, kernel_size=1)

        # 3x3 smoothing (optional but recommended)
        self.smooth1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.smooth2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.smooth3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c1 = self.layer1(self.layer0(x))   # 256
        c2 = self.layer2(c1)               # 512
        c3 = self.layer3(c2)               # 1024
        c4 = self.layer4(c3)               # 2048

        f1 = F.relu(self.smooth1(F.relu(self.reduce1(c1))))
        f2 = F.relu(self.smooth2(F.relu(self.reduce2(c2))))
        f3 = F.relu(self.smooth3(F.relu(self.reduce3(c3))))
        f4 = F.relu(self.reduce4(c4))  # f4 không cần smooth (sẽ được upsample)

        return [f1, f2, f3, f4]  # 64, 128, 256, 512



class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=128):
        super().__init__()
        # in_channels_list = [64, 128, 256, 512] từ FeatureExtractor
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_c, out_channels, kernel_size=1) 
            for in_c in in_channels_list
        ])
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, features):
        # features = [f1, f2, f3, f4] từ nhỏ đến lớn
        f1, f2, f3, f4 = features

        # Lateral connections
        lat1 = self.lateral_convs[0](f1)  # 64  → 128
        lat2 = self.lateral_convs[1](f2)  # 128 → 128
        lat3 = self.lateral_convs[2](f3)  # 256 → 128
        lat4 = self.lateral_convs[3](f4)  # 512 → 128

        # Top-down pathway
        p4 = lat4
        p3 = self.smooth_convs[2](lat3 + F.interpolate(p4, size=lat3.shape[2:], mode='nearest'))
        p2 = self.smooth_convs[1](lat2 + F.interpolate(p3, size=lat2.shape[2:], mode='nearest'))
        p1 = self.smooth_convs[0](lat1 + F.interpolate(p2, size=lat1.shape[2:], mode='nearest'))

        return [p1, p2, p3, p4] 

class Output(nn.Module):
    """Detection head: score map + geometry (4 distances + angle)"""

    def __init__(self, scope: int = 512) -> None:
        super().__init__()
        self.score_head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())
        self.geo_head   = nn.Sequential(nn.Conv2d(32, 4, 1), nn.Sigmoid())
        self.angle_head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())
        self.scope = scope

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        score = self.score_head(x)
        geo = self.geo_head(x) * self.scope
        angle = (self.angle_head(x) - 0.5) * math.pi
        geometry = torch.cat([geo, angle], dim=1)
        return score, geometry


class EAST(nn.Module):
    """EAST with ResNet50 backbone - drop-in replacement"""

    def __init__(self, weights: Optional[str] = None, scope: int = 512) -> None:
        super().__init__()
        self.extract = FeatureExtractor(weights=weights)
        # ResNet50: [512+256, 128+128, 64+64]
        self.fpn = FPN(in_channels_list=[64, 128, 256, 512], out_channels=128)
        self.fusion = nn.Sequential(
            Conv(128 * 4, 128, kernel_size=1),   # 512 → 128
            Conv(128, 64, kernel_size=3, padding=1),
            Conv(64, 32, kernel_size=3, padding=1)
        )
        self.detect = Output(scope=scope)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.extract(x)             # List[Tensor] → [f1, f2, f3, f4]
        p_feats = self.fpn(feats)         # [p1, p2, p3, p4] → 128ch each
        h, w = p_feats[0].shape[2:]
        resized = []
        for f in p_feats:
            if f.shape[2:] != (h, w):
                f = F.interpolate(f, size=(h, w), mode='bilinear', align_corners=True)
            resized.append(f)
        
        merged = torch.cat(resized, dim=1)  # (B, 512, H/4, W/4)
        merged = self.fusion(merged)  
    
        return self.detect(merged)