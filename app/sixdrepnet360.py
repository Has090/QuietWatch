"""6DRepNet360 architecture and rotation helpers (thohemp/6DRepNet360, IEEE TIP 2024)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torchvision


def _normalize_vector(v: torch.Tensor) -> torch.Tensor:
    v_mag = torch.sqrt(v.pow(2).sum(dim=1, keepdim=True))
    v_mag = torch.clamp(v_mag, min=1e-8)
    return v / v_mag


def compute_rotation_matrix_from_ortho6d(poses: torch.Tensor) -> torch.Tensor:
    """Convert 6D orthogonal representation [B, 6] to rotation matrices [B, 3, 3]."""
    x_raw = poses[:, 0:3]
    y_raw = poses[:, 3:6]

    x = _normalize_vector(x_raw)
    z = _normalize_vector(torch.linalg.cross(x, y_raw, dim=1))
    y = torch.linalg.cross(z, x, dim=1)

    return torch.stack((x, y, z), dim=2)


def compute_euler_angles_from_rotation_matrices(rotation_matrices: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [B, 3, 3] to Euler angles [pitch, yaw, roll] in radians."""
    r = rotation_matrices
    sy = torch.sqrt(r[:, 0, 0] * r[:, 0, 0] + r[:, 1, 0] * r[:, 1, 0])
    singular = (sy < 1e-6).float()

    x = torch.atan2(r[:, 2, 1], r[:, 2, 2])
    y = torch.atan2(-r[:, 2, 0], sy)
    z = torch.atan2(r[:, 1, 0], r[:, 0, 0])

    xs = torch.atan2(-r[:, 1, 2], r[:, 1, 1])
    ys = torch.atan2(-r[:, 2, 0], sy)
    zs = torch.zeros_like(r[:, 1, 0])

    out = torch.empty((r.shape[0], 3), device=r.device, dtype=r.dtype)
    out[:, 0] = x * (1.0 - singular) + xs * singular
    out[:, 1] = y * (1.0 - singular) + ys * singular
    out[:, 2] = z * (1.0 - singular) + zs * singular
    return out


class SixDRepNet360(nn.Module):
    """ResNet-50 backbone predicting 6D rotation matrices for 360-degree head pose."""

    def __init__(self, block=torchvision.models.resnet.Bottleneck, layers=(3, 4, 6, 3), fc_layers: int = 1) -> None:
        self.inplanes = 64
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7)
        self.linear_reg = nn.Linear(512 * block.expansion, 6)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).flatten(1)
        return compute_rotation_matrix_from_ortho6d(self.linear_reg(x))


def load_sixdrepnet360(weights_path: str | Path, device: str | torch.device = "cpu") -> SixDRepNet360:
    """Instantiate SixDRepNet360 and load a pretrained checkpoint on the target device."""
    model = SixDRepNet360()
    ckpt = torch.load(str(weights_path), map_location=device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
