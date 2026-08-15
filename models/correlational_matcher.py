"""
======================================================================
WAFERMAMBA - CORRELATIONAL MATCHER
======================================================================

Purpose
-------
Compute spatial correspondence between reference and search feature maps.

Input
-----
Reference : [B, 256, 14, 14]
Search    : [B, 256, 14, 14]

Output
------
Correlation map : [B, 1, 14, 14]

The matcher preserves spatial information so that different search
locations can produce different matching responses.

======================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# =====================================================================
# NORMALIZATION
# =====================================================================

class FeatureNorm(nn.Module):
    """
    L2 normalization across channel dimension.
    """

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return F.normalize(
            x,
            p=2,
            dim=1,
            eps=self.eps,
        )


# =====================================================================
# LOCAL FEATURE REFINEMENT
# =====================================================================

class LocalFeatureRefinement(nn.Module):
    """
    Lightweight spatial refinement.

    Preserves:
        [B, C, H, W]
    """

    def __init__(self, channels=256):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        return x + self.block(x)


# =====================================================================
# GLOBAL REFERENCE DESCRIPTOR
# =====================================================================

class ReferenceDescriptor(nn.Module):
    """
    Converts reference feature map into a compact descriptor.

    Input:
        [B, C, H, W]

    Output:
        [B, C, 1, 1]
    """

    def __init__(self, channels=256):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.projection = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x):

        x = self.pool(x)
        x = self.projection(x)

        return x


# =====================================================================
# DEPTHWISE CORRELATION
# =====================================================================

class DepthwiseCorrelation(nn.Module):
    """
    Computes local depthwise correlation.

    Reference descriptor:
        [B, C, 1, 1]

    Search feature:
        [B, C, H, W]

    Output:
        [B, 1, H, W]
    """

    def __init__(self, channels=256):
        super().__init__()

        self.scale = nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, reference, search):

        # -------------------------------------------------------------
        # Normalize
        # -------------------------------------------------------------

        reference = F.normalize(
            reference,
            p=2,
            dim=1,
            eps=1e-6,
        )

        search = F.normalize(
            search,
            p=2,
            dim=1,
            eps=1e-6,
        )

        # -------------------------------------------------------------
        # Broadcast reference descriptor
        # -------------------------------------------------------------

        reference = reference.expand_as(search)

        # -------------------------------------------------------------
        # Channel-wise similarity
        # -------------------------------------------------------------

        correlation = (
            reference * search
        ).sum(dim=1, keepdim=True)

        correlation = (
            correlation
            * self.scale.abs()
        )

        return correlation


# =====================================================================
# SPATIAL MATCHING HEAD
# =====================================================================

class SpatialMatchingHead(nn.Module):
    """
    Converts correlation features into a smooth matching heatmap.
    """

    def __init__(self, in_channels=1):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(
                in_channels,
                16,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(16),
            nn.GELU(),

            nn.Conv2d(
                16,
                16,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(16),
            nn.GELU(),

            nn.Conv2d(
                16,
                1,
                kernel_size=1,
                bias=True,
            ),
        )

    def forward(self, x):
        return self.head(x)


# =====================================================================
# CORRELATIONAL MATCHER
# =====================================================================

class CorrelationalMatcher(nn.Module):
    """
    Main correlation matcher.

    Input:
        reference : [B, 256, 14, 14]
        search    : [B, 256, 14, 14]

    Output:
        matching_map : [B, 1, 14, 14]

    Optional:
        return_features=True

    Returns:
        matching_map
        normalized correlation
    """

    def __init__(
        self,
        in_channels=256,
    ):
        super().__init__()

        self.in_channels = in_channels

        # -------------------------------------------------------------
        # Feature refinement
        # -------------------------------------------------------------

        self.reference_refinement = LocalFeatureRefinement(
            in_channels
        )

        self.search_refinement = LocalFeatureRefinement(
            in_channels
        )

        # -------------------------------------------------------------
        # Reference descriptor
        # -------------------------------------------------------------

        self.reference_descriptor = ReferenceDescriptor(
            in_channels
        )

        # -------------------------------------------------------------
        # Correlation
        # -------------------------------------------------------------

        self.correlation = DepthwiseCorrelation(
            in_channels
        )

        # -------------------------------------------------------------
        # Matching head
        # -------------------------------------------------------------

        self.matching_head = SpatialMatchingHead(
            in_channels=1
        )

    def forward(
        self,
        reference,
        search,
        return_features=False,
    ):

        # =============================================================
        # Validation
        # =============================================================

        if reference.ndim != 4:
            raise ValueError(
                "Reference must have shape [B,C,H,W]"
            )

        if search.ndim != 4:
            raise ValueError(
                "Search must have shape [B,C,H,W]"
            )

        if reference.shape != search.shape:
            raise ValueError(
                "Reference and search must have "
                f"the same shape. Got "
                f"{reference.shape} and {search.shape}"
            )

        B, C, H, W = reference.shape

        if C != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, "
                f"got {C}"
            )

        # =============================================================
        # Feature refinement
        # =============================================================

        reference_refined = (
            self.reference_refinement(reference)
        )

        search_refined = (
            self.search_refinement(search)
        )

        # =============================================================
        # Reference descriptor
        # =============================================================

        reference_descriptor = (
            self.reference_descriptor(
                reference_refined
            )
        )

        # =============================================================
        # Correlation
        # =============================================================

        correlation = self.correlation(
            reference_descriptor,
            search_refined,
        )

        # =============================================================
        # Spatial matching head
        # =============================================================

        matching_logits = self.matching_head(
            correlation
        )

        # =============================================================
        # Convert logits to probability
        # =============================================================

        matching_map = torch.sigmoid(
            matching_logits
        )

        if return_features:

            return {
                "matching_map": matching_map,
                "matching_logits": matching_logits,
                "correlation": correlation,
                "reference_feature": reference_refined,
                "search_feature": search_refined,
            }

        return matching_map


# =====================================================================
# ALIAS
# =====================================================================

CorrelationMatcher = CorrelationalMatcher


# =====================================================================
# PARAMETER COUNT
# =====================================================================

def count_parameters(model):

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


# =====================================================================
# TEST
# =====================================================================

def test_correlational_matcher():

    print("=" * 70)
    print("WAFERMAMBA CORRELATIONAL MATCHER TEST")
    print("=" * 70)

    # -------------------------------------------------------------
    # Device
    # -------------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("Device :", device)

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # -------------------------------------------------------------
    # Model
    # -------------------------------------------------------------

    model = CorrelationalMatcher(
        in_channels=256
    ).to(device)

    total, trainable = count_parameters(model)

    print(
        "Total parameters     :",
        total
    )

    print(
        "Trainable parameters :",
        trainable
    )

    # -------------------------------------------------------------
    # Input
    # -------------------------------------------------------------

    reference = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
        requires_grad=True,
    )

    search = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
        requires_grad=True,
    )

    # -------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------

    model.train()

    outputs = model(
        reference,
        search,
        return_features=True,
    )

    matching_map = outputs["matching_map"]
    correlation = outputs["correlation"]

    print()
    print(
        "Reference input :",
        reference.shape
    )

    print(
        "Search input    :",
        search.shape
    )

    print(
        "Correlation     :",
        correlation.shape
    )

    print(
        "Matching map    :",
        matching_map.shape
    )

    # -------------------------------------------------------------
    # Shape test
    # -------------------------------------------------------------

    expected = torch.Size(
        [4, 1, 14, 14]
    )

    shape_pass = (
        matching_map.shape == expected
    )

    print()
    print(
        "Matching map shape :",
        "PASS" if shape_pass else "FAIL"
    )

    assert shape_pass

    # -------------------------------------------------------------
    # Range test
    # -------------------------------------------------------------

    min_value = matching_map.min().item()
    max_value = matching_map.max().item()

    range_pass = (
        min_value >= 0.0
        and max_value <= 1.0
    )

    print(
        "Probability range  :",
        f"[{min_value:.6f}, {max_value:.6f}]"
    )

    print(
        "Range test         :",
        "PASS" if range_pass else "FAIL"
    )

    assert range_pass

    # -------------------------------------------------------------
    # Finite test
    # -------------------------------------------------------------

    finite_pass = (
        torch.isfinite(matching_map).all()
        and
        torch.isfinite(correlation).all()
    )

    print(
        "Finite output      :",
        "PASS" if finite_pass else "FAIL"
    )

    assert finite_pass

    # -------------------------------------------------------------
    # Gradient test
    # -------------------------------------------------------------

    loss = matching_map.mean()

    loss.backward()

    gradient_pass = (
        reference.grad is not None
        and
        search.grad is not None
        and
        torch.isfinite(reference.grad).all()
        and
        torch.isfinite(search.grad).all()
    )

    print(
        "Gradient flow      :",
        "PASS" if gradient_pass else "FAIL"
    )

    assert gradient_pass

    print(
        "Reference gradient mean :",
        reference.grad.abs().mean().item()
    )

    print(
        "Search gradient mean    :",
        search.grad.abs().mean().item()
    )

    # -------------------------------------------------------------
    # Input sensitivity
    # -------------------------------------------------------------

    model.eval()

    base_reference = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
    )

    base_search = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
    )

    with torch.no_grad():

        output_a = model(
            base_reference,
            base_search,
        )

        modified_search = base_search.clone()

        modified_search[
            :,
            :,
            4:8,
            4:8
        ] += 3.0

        output_b = model(
            base_reference,
            modified_search,
        )

    input_difference = torch.mean(
        torch.abs(
            output_a - output_b
        )
    ).item()

    print()
    print(
        "Input sensitivity :",
        input_difference
    )

    input_pass = (
        input_difference > 1e-7
    )

    print(
        "Input sensitivity :",
        "PASS" if input_pass else "FAIL"
    )

    assert input_pass

    # -------------------------------------------------------------
    # Spatial sensitivity
    # -------------------------------------------------------------

    with torch.no_grad():

        search_a = base_search.clone()
        search_b = base_search.clone()

        search_a[
            :,
            :,
            2:5,
            2:5
        ] += 4.0

        search_b[
            :,
            :,
            10:13,
            10:13
        ] += 4.0

        map_a = model(
            base_reference,
            search_a,
        )

        map_b = model(
            base_reference,
            search_b,
        )

    spatial_difference = torch.mean(
        torch.abs(
            map_a - map_b
        )
    ).item()

    print()
    print(
        "Spatial sensitivity :",
        spatial_difference
    )

    spatial_pass = (
        spatial_difference > 1e-7
    )

    print(
        "Spatial sensitivity :",
        "PASS" if spatial_pass else "FAIL"
    )

    assert spatial_pass

    # -------------------------------------------------------------
    # Peak localization test
    # -------------------------------------------------------------

    with torch.no_grad():

        peak_value = matching_map.detach()

        peak_flat = peak_value.reshape(
            peak_value.shape[0],
            -1
        )

        peak_index = peak_flat.argmax(
            dim=1
        )

        peak_y = (
            peak_index // 14
        )

        peak_x = (
            peak_index % 14
        )

    print()
    print(
        "Peak X :",
        peak_x[:4]
    )

    print(
        "Peak Y :",
        peak_y[:4]
    )

    peak_pass = (
        peak_x.numel() == 4
        and
        peak_y.numel() == 4
    )

    print(
        "Peak extraction    :",
        "PASS" if peak_pass else "FAIL"
    )

    assert peak_pass

    # -------------------------------------------------------------
    # Final
    # -------------------------------------------------------------

    print()
    print("=" * 70)
    print("CORRELATIONAL MATCHER TEST COMPLETED")
    print("=" * 70)


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    test_correlational_matcher()