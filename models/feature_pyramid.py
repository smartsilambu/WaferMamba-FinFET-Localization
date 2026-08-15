"""
WaferMamba - Feature Pyramid Network
=====================================

Phase 2:
DUAL-SCALE INPUTS & SCALING ALIGNMENT

Flow:
    Search Image
          \
           -> Multi-Scale CNN -> Feature Pyramid -> 14x14 Feature
          /
    Reference Image

Output:
    [B, 256, 14, 14]

Designed for:
    - FinFET localization
    - Wafer/SEM images
    - Reference/Search image matching
    - WaferMamba pipeline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# BASIC CONVOLUTION BLOCK
# ============================================================

class ConvBNAct(nn.Module):
    """
    Convolution + BatchNorm + ReLU
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ============================================================
# RESIDUAL BLOCK
# ============================================================

class ResidualBlock(nn.Module):
    """
    Lightweight residual block.

    Keeps the model computationally reasonable for CPU
    while providing stronger feature extraction.
    """

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out


# ============================================================
# FEATURE PYRAMID NETWORK
# ============================================================

class FeaturePyramidNetwork(nn.Module):
    """
    Lightweight Feature Pyramid Network.

    Input:
        [B, 1, H, W]

    For 224x224 input:

        C2 -> 56x56
        C3 -> 28x28
        C4 -> 14x14

    Final output:

        P2/P3/P4 fused -> [B, 256, 14, 14]

    This provides multi-scale information while keeping
    the output compatible with the existing WaferMamba
    localization pipeline.
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=256
    ):
        super().__init__()

        # ----------------------------------------------------
        # STEM
        # ----------------------------------------------------

        self.stem = nn.Sequential(

            ConvBNAct(
                in_channels,
                32,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            ConvBNAct(
                32,
                32,
                kernel_size=3,
                stride=2,
                padding=1
            )
        )

        # 224 -> 56

        # ----------------------------------------------------
        # LEVEL C2
        # ----------------------------------------------------

        self.stage2 = nn.Sequential(

            ConvBNAct(
                32,
                64,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            ResidualBlock(64),

            ResidualBlock(64)
        )

        # 56x56

        # ----------------------------------------------------
        # DOWN SAMPLE -> C3
        # ----------------------------------------------------

        self.down3 = ConvBNAct(
            64,
            128,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.stage3 = nn.Sequential(

            ResidualBlock(128),

            ResidualBlock(128)
        )

        # 56 -> 28

        # ----------------------------------------------------
        # DOWN SAMPLE -> C4
        # ----------------------------------------------------

        self.down4 = ConvBNAct(
            128,
            256,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.stage4 = nn.Sequential(

            ResidualBlock(256),

            ResidualBlock(256)
        )

        # 28 -> 14

        # ----------------------------------------------------
        # LATERAL PROJECTIONS
        # ----------------------------------------------------

        self.lateral2 = nn.Conv2d(
            64,
            out_channels,
            kernel_size=1
        )

        self.lateral3 = nn.Conv2d(
            128,
            out_channels,
            kernel_size=1
        )

        self.lateral4 = nn.Conv2d(
            256,
            out_channels,
            kernel_size=1
        )

        # ----------------------------------------------------
        # PYRAMID SMOOTHING
        # ----------------------------------------------------

        self.smooth2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.smooth3 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.smooth4 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # FINAL FUSION
        # ----------------------------------------------------

        self.fusion = nn.Sequential(

            nn.Conv2d(
                out_channels * 3,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # FINAL NORMALIZATION
        # ----------------------------------------------------

        self.output_norm = nn.BatchNorm2d(out_channels)

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        # ----------------------------------------------------
        # INPUT
        # ----------------------------------------------------

        if x.ndim != 4:

            raise ValueError(
                f"Expected input [B,C,H,W], got {x.shape}"
            )

        # ----------------------------------------------------
        # STEM
        # ----------------------------------------------------

        x = self.stem(x)

        # ----------------------------------------------------
        # C2
        # ----------------------------------------------------

        c2 = self.stage2(x)

        # ----------------------------------------------------
        # C3
        # ----------------------------------------------------

        x = self.down3(c2)

        c3 = self.stage3(x)

        # ----------------------------------------------------
        # C4
        # ----------------------------------------------------

        x = self.down4(c3)

        c4 = self.stage4(x)

        # ----------------------------------------------------
        # LATERAL FEATURES
        # ----------------------------------------------------

        p4 = self.lateral4(c4)

        p3 = self.lateral3(c3)

        p2 = self.lateral2(c2)

        # ----------------------------------------------------
        # TOP-DOWN PYRAMID
        # ----------------------------------------------------

        p3 = p3 + F.interpolate(
            p4,
            size=p3.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        p2 = p2 + F.interpolate(
            p3,
            size=p2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # ----------------------------------------------------
        # SMOOTHING
        # ----------------------------------------------------

        p4 = self.smooth4(p4)

        p3 = self.smooth3(p3)

        p2 = self.smooth2(p2)

        # ----------------------------------------------------
        # ALIGN ALL FEATURES TO 14x14
        # ----------------------------------------------------

        target_size = p4.shape[-2:]

        p2_14 = F.adaptive_avg_pool2d(
            p2,
            target_size
        )

        p3_14 = F.adaptive_avg_pool2d(
            p3,
            target_size
        )

        p4_14 = F.adaptive_avg_pool2d(
            p4,
            target_size
        )

        # ----------------------------------------------------
        # CONCATENATE
        # ----------------------------------------------------

        fused = torch.cat(
            [
                p2_14,
                p3_14,
                p4_14
            ],
            dim=1
        )

        # ----------------------------------------------------
        # FINAL FUSION
        # ----------------------------------------------------

        output = self.fusion(fused)

        output = self.output_norm(output)

        return output


# ============================================================
# DUAL-SCALE FEATURE PYRAMID
# ============================================================

class DualScaleFeaturePyramid(nn.Module):
    """
    Processes reference and search images using the same
    Feature Pyramid Network.

    This is important because reference and search images
    must exist in the same feature embedding space.

    Input:

        reference:
            [B,1,224,224]

        search:
            [B,1,224,224]

    Output:

        reference_feature:
            [B,256,14,14]

        search_feature:
            [B,256,14,14]
    """

    def __init__(
        self,
        in_channels=1,
        out_channels=256
    ):
        super().__init__()

        self.fpn = FeaturePyramidNetwork(
            in_channels=in_channels,
            out_channels=out_channels
        )

    def forward(
        self,
        reference,
        search
    ):

        if reference.ndim != 4:
            raise ValueError(
                f"Reference must be [B,C,H,W], got {reference.shape}"
            )

        if search.ndim != 4:
            raise ValueError(
                f"Search must be [B,C,H,W], got {search.shape}"
            )

        # Same encoder weights
        reference_feature = self.fpn(reference)

        search_feature = self.fpn(search)

        return reference_feature, search_feature


# ============================================================
# SIMPLE FEATURE PYRAMID TEST
# ============================================================

def test_feature_pyramid():

    print("=" * 70)
    print("WAFERMAMBA FEATURE PYRAMID TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print()
    print("Device :", device)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = FeaturePyramidNetwork(
        in_channels=1,
        out_channels=256
    ).to(device)

    model.eval()

    # --------------------------------------------------------
    # PARAMETERS
    # --------------------------------------------------------

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters     :", total_params)
    print("Trainable parameters :", trainable_params)

    # --------------------------------------------------------
    # TEST INPUT
    # --------------------------------------------------------

    x = torch.randn(
        4,
        1,
        224,
        224,
        device=device
    )

    # --------------------------------------------------------
    # FORWARD
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(x)

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    print()
    print("Input shape  :", x.shape)
    print("Output shape :", output.shape)

    # --------------------------------------------------------
    # SHAPE TEST
    # --------------------------------------------------------

    expected_shape = (
        4,
        256,
        14,
        14
    )

    assert output.shape == expected_shape, (
        f"Expected {expected_shape}, "
        f"got {output.shape}"
    )

    print("Output shape : PASS")

    # --------------------------------------------------------
    # FINITE TEST
    # --------------------------------------------------------

    assert torch.isfinite(output).all()

    print("Finite output : PASS")

    # --------------------------------------------------------
    # GRADIENT TEST
    # --------------------------------------------------------

    model.train()

    x_grad = torch.randn(
        2,
        1,
        224,
        224,
        device=device,
        requires_grad=True
    )

    y = model(x_grad)

    loss = y.mean()

    loss.backward()

    assert x_grad.grad is not None

    print("Gradient flow : PASS")

    # --------------------------------------------------------
    # GRADIENT MAGNITUDE
    # --------------------------------------------------------

    grad_mean = x_grad.grad.abs().mean().item()

    print(
        "Input gradient mean :",
        grad_mean
    )

    # --------------------------------------------------------
    # DUAL SCALE TEST
    # --------------------------------------------------------

    print()
    print("Testing dual-scale encoder...")

    dual_model = DualScaleFeaturePyramid(
        in_channels=1,
        out_channels=256
    ).to(device)

    dual_model.eval()

    reference = torch.randn(
        4,
        1,
        224,
        224,
        device=device
    )

    search = torch.randn(
        4,
        1,
        224,
        224,
        device=device
    )

    with torch.no_grad():

        ref_feature, search_feature = dual_model(
            reference,
            search
        )

    print(
        "Reference feature :",
        ref_feature.shape
    )

    print(
        "Search feature    :",
        search_feature.shape
    )

    assert ref_feature.shape == (
        4,
        256,
        14,
        14
    )

    assert search_feature.shape == (
        4,
        256,
        14,
        14
    )

    print("Dual-scale output : PASS")

    # --------------------------------------------------------
    # DIFFERENT INPUT SENSITIVITY
    # --------------------------------------------------------

    image_a = torch.zeros(
        1,
        1,
        224,
        224,
        device=device
    )

    image_b = torch.ones(
        1,
        1,
        224,
        224,
        device=device
    )

    with torch.no_grad():

        feature_a = model(image_a)

        feature_b = model(image_b)

    difference = (
        feature_a - feature_b
    ).abs().mean().item()

    print()
    print(
        "Input sensitivity :",
        difference
    )

    assert difference > 0

    print("Spatial sensitivity : PASS")

    # --------------------------------------------------------
    # COMPLETED
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FEATURE PYRAMID TEST COMPLETED")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_feature_pyramid()