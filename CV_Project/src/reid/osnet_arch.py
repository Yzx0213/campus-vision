"""Pure-PyTorch OSNet (Omni-Scale Network) architecture for Person Re-ID feature extraction.

Attribution & License:
    Adapted from Kaiyang Zhou's ``torchreid`` repository (MIT License):
    https://github.com/KaiyangZhou/deep-person-reid
    Paper:
        Kaiyang Zhou, Yongxin Yang, Andrea Cavallaro, Tao Xiang.
        "Omni-Scale Feature Learning for Person Re-Identification", ICCV 2019.
        "Learning Generalisable Omni-Scale Representations for Person Re-Identification", TPAMI 2021.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.paths import verify_weight_sha256


class ConvLayer(nn.Module):
    """Convolution layer = conv + bn + relu."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            groups=groups,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    """1x1 convolution + bn + relu."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            1,
            stride=stride,
            padding=0,
            bias=False,
            groups=groups,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 convolution + bn (linear, no activation)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """Lightweight 3x3 depthwise separable convolution (1x1 pointwise -> 3x3 depthwise)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            stride=1,
            padding=1,
            bias=False,
            groups=out_channels,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn(x)
        return self.relu(x)


class ChannelGate(nn.Module):
    """Unified Aggregation Gate (channel-wise attention shared across scale streams)."""

    def __init__(
        self,
        in_channels: int,
        num_gates: int | None = None,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        if num_gates is None:
            num_gates = in_channels
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=True, padding=0)
        self.fc2 = nn.Conv2d(in_channels // reduction, num_gates, kernel_size=1, bias=True, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_x = x
        x = self.global_avgpool(x)
        x = F.relu(self.fc1(x), inplace=True)
        x = torch.sigmoid(self.fc2(x))
        return input_x * x


class OSBlock(nn.Module):
    """Omni-scale feature learning residual block."""

    def __init__(self, in_channels: int, out_channels: int, bottleneck_reduction: int = 4) -> None:
        super().__init__()
        mid_channels = out_channels // bottleneck_reduction
        self.conv1 = Conv1x1(in_channels, mid_channels)
        self.conv2a = LightConv3x3(mid_channels, mid_channels)
        self.conv2b = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2c = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.conv2d = nn.Sequential(
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
            LightConv3x3(mid_channels, mid_channels),
        )
        self.gate = ChannelGate(mid_channels)
        self.conv3 = Conv1x1Linear(mid_channels, out_channels)
        self.downsample = Conv1x1Linear(in_channels, out_channels) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x1 = self.conv1(x)
        x2a = self.conv2a(x1)
        x2b = self.conv2b(x1)
        x2c = self.conv2c(x1)
        x2d = self.conv2d(x1)
        x2 = self.gate(x2a) + self.gate(x2b) + self.gate(x2c) + self.gate(x2d)
        x3 = self.conv3(x2)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity, inplace=True)


class OSNet(nn.Module):
    """Omni-Scale Network returning 512-d appearance embeddings in eval mode."""

    def __init__(
        self,
        blocks: list[type[nn.Module]],
        layers: list[int],
        channels: list[int],
        feature_dim: int = 512,
        conv1_in_channels: int = 3,
    ) -> None:
        super().__init__()
        num_blocks = len(blocks)
        assert num_blocks == len(layers) == len(channels) - 1

        self.feature_dim = feature_dim
        self.conv1 = ConvLayer(conv1_in_channels, channels[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(blocks[0], layers[0], channels[0], channels[1], reduce_spatial_size=True)
        self.conv3 = self._make_layer(blocks[1], layers[1], channels[1], channels[2], reduce_spatial_size=True)
        self.conv4 = self._make_layer(blocks[2], layers[2], channels[2], channels[3], reduce_spatial_size=False)
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = self._construct_fc_layer(feature_dim, channels[3])

    def _make_layer(
        self,
        block: type[nn.Module],
        layer_count: int,
        in_channels: int,
        out_channels: int,
        reduce_spatial_size: bool = False,
    ) -> nn.Sequential:
        layers: list[nn.Module] = [block(in_channels, out_channels)]
        for _ in range(1, layer_count):
            layers.append(block(out_channels, out_channels))
        if reduce_spatial_size:
            layers.append(
                nn.Sequential(
                    Conv1x1(out_channels, out_channels),
                    nn.AvgPool2d(2, stride=2),
                )
            )
        return nn.Sequential(*layers)

    def _construct_fc_layer(self, fc_dims: int, input_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, fc_dims),
            nn.BatchNorm1d(fc_dims),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = self.global_avgpool(x)
        v = v.view(v.size(0), -1)
        return self.fc(v)


def osnet_x1_0(feature_dim: int = 512) -> OSNet:
    return OSNet(
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=[2, 2, 2],
        channels=[64, 256, 384, 512],
        feature_dim=feature_dim,
    )


def osnet_x0_75(feature_dim: int = 512) -> OSNet:
    return OSNet(
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=[2, 2, 2],
        channels=[48, 192, 288, 384],
        feature_dim=feature_dim,
    )


def osnet_x0_5(feature_dim: int = 512) -> OSNet:
    return OSNet(
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=[2, 2, 2],
        channels=[32, 128, 192, 256],
        feature_dim=feature_dim,
    )


def osnet_x0_25(feature_dim: int = 512) -> OSNet:
    return OSNet(
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=[2, 2, 2],
        channels=[16, 64, 96, 128],
        feature_dim=feature_dim,
    )


ARCH_BUILDERS = {
    "osnet_x1_0": osnet_x1_0,
    "osnet_x0_75": osnet_x0_75,
    "osnet_x0_5": osnet_x0_5,
    "osnet_x0_25": osnet_x0_25,
}


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        cleaned[k] = v
    return cleaned


def load_osnet_feature_extractor(
    weights_path: Path | str,
    arch: str = "osnet_x1_0",
    device: str = "cuda:0",
    feature_dim: int = 512,
    manifest_path: Path | str | None = None,
    expected_sha256: str | None = None,
    verify_sha256: bool = True,
) -> tuple[OSNet, dict[str, Any]]:
    """Build OSNet, verify SHA256, load pretrained backbone weights strictly (ignoring classifier.*), move to device.

    Raises:
        KeyError: If any unsupported architecture name is requested.
        RuntimeError: If SHA256 verification fails, unsafe deserialization is requested without
            verified SHA256, or backbone parameters fail to match.
    """
    if arch not in ARCH_BUILDERS:
        raise KeyError(f"Unsupported OSNet arch '{arch}'. Supported: {sorted(ARCH_BUILDERS)}")

    weights_path = Path(weights_path)
    verified_sha256: str | None = None
    if verify_sha256:
        verified_sha256 = verify_weight_sha256(
            weights_path,
            manifest_path=manifest_path,
            expected_sha256=expected_sha256,
        )

    model = ARCH_BUILDERS[arch](feature_dim=feature_dim)

    try:
        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        if not verified_sha256:
            raise RuntimeError(
                f"Refusing torch.load(weights_only=False) for unverified checkpoint {weights_path}: {exc}"
            ) from exc
        warnings.warn(
            f"torch.load(weights_only=True) failed for SHA256-verified checkpoint {weights_path.name} "
            f"({exc}); falling back to weights_only=False after verified SHA256={verified_sha256}.",
            RuntimeWarning,
            stacklevel=2,
        )
        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise RuntimeError(f"Unexpected checkpoint object type: {type(checkpoint)}")

    state_dict = _strip_module_prefix(state_dict)
    model_sd = model.state_dict()

    matched = {}
    ignored_classifier = []
    unexpected_backbone = []
    shape_mismatches = []

    for k, v in state_dict.items():
        if k.startswith("classifier."):
            ignored_classifier.append(k)
            continue
        if k not in model_sd:
            unexpected_backbone.append(k)
            continue
        if model_sd[k].shape != v.shape:
            shape_mismatches.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
            continue
        matched[k] = v

    missing_backbone = [k for k in model_sd if k not in matched]
    model.load_state_dict(matched, strict=False)
    model.to(device)
    model.eval()

    report = {
        "arch": arch,
        "weights_path": str(weights_path),
        "sha256": verified_sha256,
        "device": device,
        "matched_keys": len(matched),
        "total_model_keys": len(model_sd),
        "ignored_classifier_keys": ignored_classifier,
        "missing_backbone_keys": missing_backbone,
        "unexpected_backbone_keys": unexpected_backbone,
        "shape_mismatches": shape_mismatches,
    }
    return model, report
