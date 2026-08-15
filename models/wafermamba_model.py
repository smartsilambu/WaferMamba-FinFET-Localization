# ================================================================
# WAFERMAMBA FINFET MODEL
# ================================================================
#
# Input:
#   Reference image : [B, 1, 224, 224]
#   Search image    : [B, 1, 224, 224]
#
# Output:
#   Prediction      : [B, 4]
#   Format          : [X, Y, Width, Height]
#
# Internal:
#   Feature         : [B, 256, 14, 14]
#   Matching map    : [B, 1, 14, 14]
#   Mamba sequence  : [B, 196, 128]
#
# Compatible with:
#   models/localization_head.py
# ================================================================

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# IMPORT LOCALIZATION HEAD
# ================================================================

try:
    from .localization_head import LocalizationHead
except ImportError:
    from localization_head import LocalizationHead


# ================================================================
# FEATURE EXTRACTOR
# ================================================================

class FinFETFeatureExtractor(nn.Module):
    """
    CNN feature extractor.

    Input:
        [B, 1, 224, 224]

    Output:
        [B, 256, 14, 14]
    """

    def __init__(
        self,
        in_channels=1,
        feature_channels=256
    ):
        super().__init__()

        self.in_channels = in_channels
        self.feature_channels = feature_channels

        # --------------------------------------------------------
        # 224 -> 112
        # --------------------------------------------------------

        self.block1 = nn.Sequential(

            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.GELU()
        )

        # --------------------------------------------------------
        # 112 -> 56
        # --------------------------------------------------------

        self.block2 = nn.Sequential(

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.GELU()
        )

        # --------------------------------------------------------
        # 56 -> 28
        # --------------------------------------------------------

        self.block3 = nn.Sequential(

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.GELU()
        )

        # --------------------------------------------------------
        # 28 -> 14
        # --------------------------------------------------------

        self.block4 = nn.Sequential(

            nn.Conv2d(
                128,
                feature_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(feature_channels),

            nn.GELU()
        )

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "Input must have shape [B,C,H,W]. "
                f"Got {x.shape}"
            )

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        return x


# ================================================================
# FEATURE MATCHING
# ================================================================

class SpatialFeatureMatcher(nn.Module):
    """
    Matches reference and search feature maps.

    Input:
        Reference : [B, C, 14, 14]
        Search    : [B, C, 14, 14]

    Output:
        Matching map : [B, 1, 14, 14]
    """

    def __init__(
        self,
        feature_channels=256
    ):
        super().__init__()

        self.feature_channels = feature_channels

        self.matching_head = nn.Sequential(

            nn.Conv2d(
                feature_channels,
                128,
                kernel_size=1,
                bias=True
            ),

            nn.BatchNorm2d(128),

            nn.GELU(),

            nn.Conv2d(
                128,
                1,
                kernel_size=1,
                bias=True
            )
        )

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(
        self,
        reference_feature,
        search_feature
    ):

        # --------------------------------------------------------
        # Normalize features
        # --------------------------------------------------------

        reference_normalized = F.normalize(
            reference_feature,
            p=2,
            dim=1
        )

        search_normalized = F.normalize(
            search_feature,
            p=2,
            dim=1
        )

        # --------------------------------------------------------
        # Element-wise similarity
        # --------------------------------------------------------

        similarity = (
            reference_normalized
            * search_normalized
        )

        similarity = similarity.sum(
            dim=1,
            keepdim=True
        )

        # --------------------------------------------------------
        # Learnable matching refinement
        # --------------------------------------------------------

        matching_map = self.matching_head(
            similarity.repeat(
                1,
                self.feature_channels,
                1,
                1
            )
        )

        return matching_map


# ================================================================
# MAMBA-LIKE SEQUENCE PROCESSOR
# ================================================================

class SpatialSequenceProcessor(nn.Module):
    """
    Converts [B,256,14,14] into
    [B,196,128].

    This module provides the sequence representation required
    by LocalizationHead.
    """

    def __init__(
        self,
        feature_channels=256,
        mamba_dim=128
    ):
        super().__init__()

        self.feature_channels = feature_channels
        self.mamba_dim = mamba_dim

        # --------------------------------------------------------
        # Channel projection
        # --------------------------------------------------------

        self.projection = nn.Sequential(

            nn.Conv2d(
                feature_channels,
                mamba_dim,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(mamba_dim),

            nn.GELU()
        )

        # --------------------------------------------------------
        # Sequence processing
        # --------------------------------------------------------

        self.norm1 = nn.LayerNorm(
            mamba_dim
        )

        self.linear1 = nn.Linear(
            mamba_dim,
            mamba_dim
        )

        self.linear2 = nn.Linear(
            mamba_dim,
            mamba_dim
        )

        self.norm2 = nn.LayerNorm(
            mamba_dim
        )

        self.activation = nn.GELU()

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(self, feature):

        # --------------------------------------------------------
        # [B,256,14,14]
        # ->
        # [B,128,14,14]
        # --------------------------------------------------------

        x = self.projection(
            feature
        )

        batch_size = x.shape[0]

        # --------------------------------------------------------
        # [B,128,14,14]
        # ->
        # [B,196,128]
        # --------------------------------------------------------

        x = x.flatten(
            2
        )

        x = x.transpose(
            1,
            2
        )

        # --------------------------------------------------------
        # Residual sequence block
        # --------------------------------------------------------

        residual = x

        x = self.norm1(
            x
        )

        x = self.linear1(
            x
        )

        x = self.activation(
            x
        )

        x = self.linear2(
            x
        )

        x = x + residual

        x = self.norm2(
            x
        )

        return x


# ================================================================
# WAFERMAMBA FINFET
# ================================================================

class WaferMambaFinFET(nn.Module):
    """
    Main WaferMamba FINFET localization model.

    IMPORTANT:
        The official class name is WaferMambaFinFET.

    Compatibility aliases are provided at the bottom so older
    train.py / test.py files can import different names.
    """

    def __init__(
        self,
        feature_channels=256,
        mamba_dim=128,
        feature_dim=None,
        in_channels=1,
        heatmap_size=14
    ):
        super().__init__()

        # --------------------------------------------------------
        # Backward compatibility
        # --------------------------------------------------------

        if feature_dim is not None:
            feature_channels = feature_dim

        self.feature_channels = feature_channels
        self.mamba_dim = mamba_dim
        self.heatmap_size = heatmap_size

        # --------------------------------------------------------
        # Shared feature extractor
        # --------------------------------------------------------

        self.feature_extractor = (
            FinFETFeatureExtractor(
                in_channels=in_channels,
                feature_channels=feature_channels
            )
        )

        # --------------------------------------------------------
        # Feature matcher
        # --------------------------------------------------------

        self.matcher = SpatialFeatureMatcher(
            feature_channels=feature_channels
        )

        # --------------------------------------------------------
        # Sequence processor
        # --------------------------------------------------------

        self.sequence_processor = (
            SpatialSequenceProcessor(
                feature_channels=feature_channels,
                mamba_dim=mamba_dim
            )
        )

        # --------------------------------------------------------
        # Localization head
        # --------------------------------------------------------

        self.localization_head = LocalizationHead(
            mamba_dim=mamba_dim,
            heatmap_size=heatmap_size
        )

    # ============================================================
    # FEATURE EXTRACTION
    # ============================================================

    def extract_features(
        self,
        image
    ):

        return self.feature_extractor(
            image
        )

    # ============================================================
    # MATCHING
    # ============================================================

    def compute_matching(
        self,
        reference_feature,
        search_feature
    ):

        return self.matcher(
            reference_feature,
            search_feature
        )

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(
        self,
        reference_image,
        search_image,
        return_intermediate=False
    ):

        # --------------------------------------------------------
        # Input validation
        # --------------------------------------------------------

        if reference_image.ndim != 4:
            raise ValueError(
                "reference_image must have shape "
                "[B,1,H,W]"
            )

        if search_image.ndim != 4:
            raise ValueError(
                "search_image must have shape "
                "[B,1,H,W]"
            )

        if (
            reference_image.shape[0]
            != search_image.shape[0]
        ):
            raise ValueError(
                "Reference and search batch sizes "
                "must be equal."
            )

        # --------------------------------------------------------
        # Reference features
        # --------------------------------------------------------

        reference_feature = (
            self.extract_features(
                reference_image
            )
        )

        # --------------------------------------------------------
        # Search features
        # --------------------------------------------------------

        search_feature = (
            self.extract_features(
                search_image
            )
        )

        # --------------------------------------------------------
        # Matching map
        # --------------------------------------------------------

        matching_logits = (
            self.compute_matching(
                reference_feature,
                search_feature
            )
        )

        # --------------------------------------------------------
        # Convert matching logits into spatial probability
        # --------------------------------------------------------

        batch_size = matching_logits.shape[0]

        matching_probability = F.softmax(
            matching_logits.reshape(
                batch_size,
                -1
            ),
            dim=1
        ).reshape(
            batch_size,
            1,
            self.heatmap_size,
            self.heatmap_size
        )

        # --------------------------------------------------------
        # Search feature -> sequence
        # --------------------------------------------------------

        mamba_sequence = (
            self.sequence_processor(
                search_feature
            )
        )

        # --------------------------------------------------------
        # Localization
        #
        # Current LocalizationHead returns:
        #     prediction, center
        # --------------------------------------------------------

        prediction, center = (
            self.localization_head(
                mamba_sequence,
                matching_probability
            )
        )

        # --------------------------------------------------------
        # Return intermediate outputs if requested
        # --------------------------------------------------------

        if return_intermediate:

            return {
                "reference_feature":
                    reference_feature,

                "search_feature":
                    search_feature,

                "matching_logits":
                    matching_logits,

                "matching_map":
                    matching_probability,

                "mamba_sequence":
                    mamba_sequence,

                "center":
                    center,

                "prediction":
                    prediction
            }

        # --------------------------------------------------------
        # Normal training/testing output
        # --------------------------------------------------------

        return prediction


# ================================================================
# BACKWARD COMPATIBILITY ALIASES
# ================================================================

# Older code may use these names.

WaferMambaFINFET = WaferMambaFinFET

FinFETWaferMamba = WaferMambaFinFET

WaferMambaModel = WaferMambaFinFET

WaferMamba = WaferMambaFinFET


# ================================================================
# PARAMETER COUNT
# ================================================================

def count_parameters(
    model
):
    """
    Returns total and trainable parameters.
    """

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ================================================================
# MODEL TEST
# ================================================================

def test_model():

    print("=" * 70)
    print("WAFERMAMBA FINFET MODEL TEST")
    print("=" * 70)

    # ------------------------------------------------------------
    # Device
    # ------------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print(
        "Device :",
        device
    )

    # ------------------------------------------------------------
    # Create model
    # ------------------------------------------------------------

    model = WaferMambaFinFET(
        feature_channels=256,
        mamba_dim=128,
        heatmap_size=14
    ).to(device)

    model.eval()

    # ------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------

    total, trainable = (
        count_parameters(model)
    )

    print()
    print(
        "Total parameters      :",
        f"{total:,}"
    )

    print(
        "Trainable parameters  :",
        f"{trainable:,}"
    )

    # ------------------------------------------------------------
    # Dummy inputs
    # ------------------------------------------------------------

    batch_size = 4

    reference = torch.randn(
        batch_size,
        1,
        224,
        224,
        device=device
    )

    search = torch.randn(
        batch_size,
        1,
        224,
        224,
        device=device
    )

    print()
    print(
        "Reference input :",
        reference.shape
    )

    print(
        "Search input    :",
        search.shape
    )

    # ------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            reference,
            search,
            return_intermediate=True
        )

    reference_feature = (
        outputs["reference_feature"]
    )

    search_feature = (
        outputs["search_feature"]
    )

    matching_map = (
        outputs["matching_map"]
    )

    mamba_sequence = (
        outputs["mamba_sequence"]
    )

    prediction = (
        outputs["prediction"]
    )

    # ------------------------------------------------------------
    # Output shapes
    # ------------------------------------------------------------

    print()
    print(
        "MODEL OUTPUTS"
    )

    print(
        "Reference feature :",
        reference_feature.shape
    )

    print(
        "Search feature    :",
        search_feature.shape
    )

    print(
        "Matching map      :",
        matching_map.shape
    )

    print(
        "Mamba sequence    :",
        mamba_sequence.shape
    )

    print(
        "Prediction        :",
        prediction.shape
    )

    # ------------------------------------------------------------
    # Sample prediction
    # ------------------------------------------------------------

    print()
    print(
        "Sample prediction:"
    )

    print(
        prediction[0].cpu()
    )

    print()
    print(
        "Format:"
    )

    print(
        "[X, Y, Width, Height]"
    )

    # ============================================================
    # TESTS
    # ============================================================

    # ------------------------------------------------------------
    # Matching map test
    # ------------------------------------------------------------

    assert matching_map.shape == (
        batch_size,
        1,
        14,
        14
    )

    spatial_sum = (
        matching_map
        .flatten(1)
        .sum(dim=1)
    )

    assert torch.allclose(
        spatial_sum,
        torch.ones_like(
            spatial_sum
        ),
        atol=1e-5
    )

    print()
    print(
        "Matching probability : PASS"
    )

    # ------------------------------------------------------------
    # Feature test
    # ------------------------------------------------------------

    assert reference_feature.shape == (
        batch_size,
        256,
        14,
        14
    )

    assert search_feature.shape == (
        batch_size,
        256,
        14,
        14
    )

    print(
        "Feature shape        : PASS"
    )

    # ------------------------------------------------------------
    # Sequence test
    # ------------------------------------------------------------

    assert mamba_sequence.shape == (
        batch_size,
        196,
        128
    )

    print(
        "Mamba output         : PASS"
    )

    # ------------------------------------------------------------
    # Localization test
    # ------------------------------------------------------------

    assert prediction.shape == (
        batch_size,
        4
    )

    print(
        "Localization output  : PASS"
    )

    # ------------------------------------------------------------
    # Range test
    # ------------------------------------------------------------

    assert torch.all(
        prediction >= 0.0
    )

    assert torch.all(
        prediction <= 1.0
    )

    print(
        "Prediction range     : PASS"
    )

    # ------------------------------------------------------------
    # Spatial sensitivity test
    # ------------------------------------------------------------

    peak_a = torch.zeros(
        1,
        1,
        14,
        14,
        device=device
    )

    peak_b = torch.zeros_like(
        peak_a
    )

    peak_a[
        0,
        0,
        2,
        2
    ] = 10.0

    peak_b[
        0,
        0,
        11,
        11
    ] = 10.0

    test_sequence = torch.randn(
        1,
        196,
        128,
        device=device
    )

    with torch.no_grad():

        center_a = (
            model.localization_head.soft_argmax(
                peak_a
            )
        )

        center_b = (
            model.localization_head.soft_argmax(
                peak_b
            )
        )

    assert (
        center_b[0, 0]
        > center_a[0, 0]
    )

    assert (
        center_b[0, 1]
        > center_a[0, 1]
    )

    print(
        "Spatial sensitivity : PASS"
    )

    # ------------------------------------------------------------
    # Gradient test
    # ------------------------------------------------------------

    model.train()

    reference_grad = torch.randn(
        2,
        1,
        224,
        224,
        device=device,
        requires_grad=True
    )

    search_grad = torch.randn(
        2,
        1,
        224,
        224,
        device=device,
        requires_grad=True
    )

    output_grad = model(
        reference_grad,
        search_grad
    )

    loss = output_grad.mean()

    model.zero_grad(
        set_to_none=True
    )

    loss.backward()

    gradient_exists = False

    for parameter in model.parameters():

        if (
            parameter.grad is not None
            and parameter.grad.abs().sum() > 0
        ):
            gradient_exists = True
            break

    assert gradient_exists

    print(
        "Gradient flow       : PASS"
    )

    # ============================================================
    # COMPLETED
    # ============================================================

    print()
    print("=" * 70)
    print(
        "WAFERMAMBA FINFET MODEL TEST COMPLETED"
    )
    print("=" * 70)


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":
    test_model()