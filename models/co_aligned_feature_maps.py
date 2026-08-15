"""
======================================================================
WAFERMAMBA - CO-ALIGNED FEATURE MAPS
======================================================================

Purpose
-------
Align reference and search feature maps into a common embedding space.

Input
-----
Reference feature : [B, 256, 14, 14]
Search feature     : [B, 256, 14, 14]

Output
------
Aligned reference  : [B, 256, 14, 14]
Aligned search     : [B, 256, 14, 14]

Optional joint map
------------------
Joint feature      : [B, 256, 14, 14]

Pipeline
--------
Search Image
      |
      v
Feature Pyramid
      |
      v
Search Feature -------------------+
                                   |
                                   v
                           Co-Alignment
                                   |
Reference Image                    |
      |                            |
      v                            |
Feature Pyramid                    |
      |                            |
      v                            |
Reference Feature -----------------+
                                   |
                                   v
                         Aligned Feature Maps
                                   |
                                   v
                         Coarse Search / Matcher
======================================================================
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Make execution robust when running:
#
# py models\co_aligned_feature_maps.py
# ---------------------------------------------------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# =====================================================================
# BASIC CONVOLUTION BLOCK
# =====================================================================

class ConvBNAct(nn.Module):
    """
    Convolution + BatchNorm + GELU.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


# =====================================================================
# FEATURE PROJECTION
# =====================================================================

class FeatureProjection(nn.Module):
    """
    Projects feature maps into a common embedding space.

    Input:
        [B, C, H, W]

    Output:
        [B, embed_dim, H, W]
    """

    def __init__(self, in_channels=256, embed_dim=128):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Conv2d(
                in_channels,
                embed_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.projection(x)


# =====================================================================
# DEPTHWISE SPATIAL REFINEMENT
# =====================================================================

class SpatialRefinement(nn.Module):
    """
    Lightweight spatial refinement.

    Preserves:
        H x W

    Input:
        [B, C, H, W]

    Output:
        [B, C, H, W]
    """

    def __init__(self, channels):
        super().__init__()

        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )

        self.pointwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x):

        residual = x

        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.norm(x)
        x = self.act(x)

        return x + residual


# =====================================================================
# CROSS ALIGNMENT
# =====================================================================

class CrossAlignment(nn.Module):
    """
    Lightweight cross-feature alignment.

    Reference and search features interact using spatial attention.

    Input:
        reference : [B, C, H, W]
        search    : [B, C, H, W]

    Output:
        aligned_reference : [B, C, H, W]
        aligned_search    : [B, C, H, W]
    """

    def __init__(
        self,
        channels=128,
        num_heads=4,
        dropout=0.0,
    ):
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads

        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        # Multi-head attention works on:
        # [B, sequence, embedding]
        self.ref_to_search = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.search_to_ref = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ref_norm = nn.LayerNorm(channels)
        self.search_norm = nn.LayerNorm(channels)

        self.ref_ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

        self.search_ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

        self.ref_ffn_norm = nn.LayerNorm(channels)
        self.search_ffn_norm = nn.LayerNorm(channels)

    def forward(self, reference, search):

        B, C, H, W = reference.shape

        # -------------------------------------------------------------
        # Convert feature maps to token sequences
        # -------------------------------------------------------------
        ref_tokens = reference.flatten(2).transpose(1, 2)
        search_tokens = search.flatten(2).transpose(1, 2)

        # Shape:
        # [B, H*W, C]
        # [B, 196, 128]

        # -------------------------------------------------------------
        # Reference queries Search
        # -------------------------------------------------------------
        ref_attn, _ = self.ref_to_search(
            query=ref_tokens,
            key=search_tokens,
            value=search_tokens,
            need_weights=False,
        )

        aligned_ref = self.ref_norm(
            ref_tokens + ref_attn
        )

        # -------------------------------------------------------------
        # Search queries Reference
        # -------------------------------------------------------------
        search_attn, _ = self.search_to_ref(
            query=search_tokens,
            key=ref_tokens,
            value=ref_tokens,
            need_weights=False,
        )

        aligned_search = self.search_norm(
            search_tokens + search_attn
        )

        # -------------------------------------------------------------
        # Feed-forward refinement
        # -------------------------------------------------------------
        aligned_ref = self.ref_ffn_norm(
            aligned_ref + self.ref_ffn(aligned_ref)
        )

        aligned_search = self.search_ffn_norm(
            aligned_search + self.search_ffn(aligned_search)
        )

        # -------------------------------------------------------------
        # Convert back to feature maps
        # -------------------------------------------------------------
        aligned_ref = (
            aligned_ref
            .transpose(1, 2)
            .reshape(B, C, H, W)
        )

        aligned_search = (
            aligned_search
            .transpose(1, 2)
            .reshape(B, C, H, W)
        )

        return aligned_ref, aligned_search


# =====================================================================
# JOINT FUSION
# =====================================================================

class JointFeatureFusion(nn.Module):
    """
    Creates a joint embedding from aligned reference/search maps.

    Output:
        [B, output_channels, H, W]
    """

    def __init__(
        self,
        channels=128,
        output_channels=256,
    ):
        super().__init__()

        # Concatenation:
        #
        # reference = 128
        # search    = 128
        #
        # total = 256

        self.fusion = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                output_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.GELU(),

            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                groups=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.GELU(),
        )

    def forward(self, reference, search):

        x = torch.cat(
            [reference, search],
            dim=1,
        )

        return self.fusion(x)


# =====================================================================
# MAIN CO-ALIGNED FEATURE MODULE
# =====================================================================

class CoAlignedFeatureMaps(nn.Module):
    """
    Main Phase-2 co-alignment module.

    Input:
        reference : [B, 256, 14, 14]
        search    : [B, 256, 14, 14]

    Output:
        aligned_reference : [B, 256, 14, 14]
        aligned_search    : [B, 256, 14, 14]
        joint_feature     : [B, 256, 14, 14]
    """

    def __init__(
        self,
        in_channels=256,
        embed_dim=128,
        output_channels=256,
        num_heads=4,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.output_channels = output_channels

        # -------------------------------------------------------------
        # Reference projection
        # -------------------------------------------------------------
        self.reference_projection = FeatureProjection(
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        # -------------------------------------------------------------
        # Search projection
        # -------------------------------------------------------------
        self.search_projection = FeatureProjection(
            in_channels=in_channels,
            embed_dim=embed_dim,
        )

        # -------------------------------------------------------------
        # Spatial refinement
        # -------------------------------------------------------------
        self.reference_spatial = SpatialRefinement(
            embed_dim
        )

        self.search_spatial = SpatialRefinement(
            embed_dim
        )

        # -------------------------------------------------------------
        # Cross alignment
        # -------------------------------------------------------------
        self.cross_alignment = CrossAlignment(
            channels=embed_dim,
            num_heads=num_heads,
        )

        # -------------------------------------------------------------
        # Joint fusion
        # -------------------------------------------------------------
        self.joint_fusion = JointFeatureFusion(
            channels=embed_dim,
            output_channels=output_channels,
        )

        # -------------------------------------------------------------
        # Final residual refinement
        # -------------------------------------------------------------
        self.reference_output = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                output_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.GELU(),
        )

        self.search_output = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                output_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.GELU(),
        )

    def forward(self, reference, search):

        # =============================================================
        # Input validation
        # =============================================================

        if reference.ndim != 4:
            raise ValueError(
                "Reference feature must be 4D "
                "[B, C, H, W]"
            )

        if search.ndim != 4:
            raise ValueError(
                "Search feature must be 4D "
                "[B, C, H, W]"
            )

        if reference.shape != search.shape:
            raise ValueError(
                "Reference and search feature maps "
                f"must have identical shapes. "
                f"Got {reference.shape} and {search.shape}"
            )

        B, C, H, W = reference.shape

        if C != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, "
                f"got {C}"
            )

        # =============================================================
        # Projection
        # =============================================================

        ref = self.reference_projection(reference)
        sea = self.search_projection(search)

        # =============================================================
        # Spatial refinement
        # =============================================================

        ref = self.reference_spatial(ref)
        sea = self.search_spatial(sea)

        # =============================================================
        # Cross-feature alignment
        # =============================================================

        ref, sea = self.cross_alignment(
            ref,
            sea,
        )

        # =============================================================
        # Convert to output channel dimension
        # =============================================================

        aligned_reference = self.reference_output(ref)
        aligned_search = self.search_output(sea)

        # =============================================================
        # Joint representation
        # =============================================================

        joint_feature = self.joint_fusion(
            ref,
            sea,
        )

        return (
            aligned_reference,
            aligned_search,
            joint_feature,
        )


# =====================================================================
# ALIAS
# =====================================================================

CoAlignedFeatureMap = CoAlignedFeatureMaps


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

def test_co_aligned_feature_maps():

    print("=" * 70)
    print("WAFERMAMBA CO-ALIGNED FEATURE MAPS TEST")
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

    # -------------------------------------------------------------
    # Reproducibility
    # -------------------------------------------------------------

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # -------------------------------------------------------------
    # Model
    # -------------------------------------------------------------

    model = CoAlignedFeatureMaps(
        in_channels=256,
        embed_dim=128,
        output_channels=256,
        num_heads=4,
    ).to(device)

    model.eval()

    total, trainable = count_parameters(model)

    print("Total parameters     :", total)
    print("Trainable parameters :", trainable)

    # -------------------------------------------------------------
    # Dummy input
    # -------------------------------------------------------------

    reference = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
    )

    search = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
    )

    # -------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------

    with torch.no_grad():

        aligned_reference, aligned_search, joint = model(
            reference,
            search,
        )

    print()
    print("Input reference :", reference.shape)
    print("Input search    :", search.shape)

    print()
    print("Aligned reference :", aligned_reference.shape)
    print("Aligned search    :", aligned_search.shape)
    print("Joint feature     :", joint.shape)

    # -------------------------------------------------------------
    # Shape test
    # -------------------------------------------------------------

    expected_shape = torch.Size(
        [4, 256, 14, 14]
    )

    shape_pass = (
        aligned_reference.shape == expected_shape
        and
        aligned_search.shape == expected_shape
        and
        joint.shape == expected_shape
    )

    print()
    print(
        "Output shape      :",
        "PASS" if shape_pass else "FAIL"
    )

    assert shape_pass

    # -------------------------------------------------------------
    # Finite test
    # -------------------------------------------------------------

    finite_pass = (
        torch.isfinite(aligned_reference).all()
        and
        torch.isfinite(aligned_search).all()
        and
        torch.isfinite(joint).all()
    )

    print(
        "Finite output     :",
        "PASS" if finite_pass else "FAIL"
    )

    assert finite_pass

    # -------------------------------------------------------------
    # Gradient test
    # -------------------------------------------------------------

    model.train()

    reference_grad = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
        requires_grad=True,
    )

    search_grad = torch.randn(
        4,
        256,
        14,
        14,
        device=device,
        requires_grad=True,
    )

    out_ref, out_search, out_joint = model(
        reference_grad,
        search_grad,
    )

    loss = (
        out_ref.mean()
        + out_search.mean()
        + out_joint.mean()
    )

    loss.backward()

    grad_pass = (
        reference_grad.grad is not None
        and
        search_grad.grad is not None
        and
        torch.isfinite(reference_grad.grad).all()
        and
        torch.isfinite(search_grad.grad).all()
    )

    print(
        "Gradient flow     :",
        "PASS" if grad_pass else "FAIL"
    )

    assert grad_pass

    print(
        "Reference gradient mean :",
        reference_grad.grad.abs().mean().item()
    )

    print(
        "Search gradient mean    :",
        search_grad.grad.abs().mean().item()
    )

    # -------------------------------------------------------------
    # Input sensitivity test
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

        _, _, joint_a = model(
            base_reference,
            base_search,
        )

        # Change only search feature
        modified_search = base_search.clone()

        modified_search[:, :, 5:9, 5:9] += 2.0

        _, _, joint_b = model(
            base_reference,
            modified_search,
        )

    sensitivity = (
        torch.mean(
            torch.abs(joint_a - joint_b)
        ).item()
    )

    print()
    print(
        "Input sensitivity :",
        sensitivity
    )

    assert sensitivity > 1e-7

    print(
        "Input sensitivity : PASS"
    )

    # -------------------------------------------------------------
    # Reference sensitivity
    # -------------------------------------------------------------

    with torch.no_grad():

        modified_reference = base_reference.clone()

        modified_reference[:, :, 4:10, 4:10] += 2.0

        _, _, joint_c = model(
            modified_reference,
            base_search,
        )

    reference_sensitivity = (
        torch.mean(
            torch.abs(joint_a - joint_c)
        ).item()
    )

    print(
        "Reference sensitivity :",
        reference_sensitivity
    )

    assert reference_sensitivity > 1e-7

    print(
        "Reference sensitivity : PASS"
    )

    # -------------------------------------------------------------
    # Spatial sensitivity
    # -------------------------------------------------------------

    with torch.no_grad():

        spatial_a = base_search.clone()

        spatial_b = base_search.clone()

        # Move strong activation to another spatial region
        spatial_a[:, :, 2:5, 2:5] += 3.0
        spatial_b[:, :, 10:13, 10:13] += 3.0

        _, _, spatial_out_a = model(
            base_reference,
            spatial_a,
        )

        _, _, spatial_out_b = model(
            base_reference,
            spatial_b,
        )

    spatial_difference = (
        torch.mean(
            torch.abs(
                spatial_out_a - spatial_out_b
            )
        ).item()
    )

    print()
    print(
        "Spatial sensitivity :",
        spatial_difference
    )

    spatial_pass = spatial_difference > 1e-7

    print(
        "Spatial sensitivity :",
        "PASS" if spatial_pass else "FAIL"
    )

    assert spatial_pass

    # -------------------------------------------------------------
    # Pair sensitivity
    # -------------------------------------------------------------

    with torch.no_grad():

        same_reference = base_reference.clone()

        search_1 = base_search.clone()
        search_2 = base_search.clone()

        search_1[:, :, 3:6, 3:6] += 2.0
        search_2[:, :, 9:12, 9:12] += 2.0

        _, _, pair_1 = model(
            same_reference,
            search_1,
        )

        _, _, pair_2 = model(
            same_reference,
            search_2,
        )

    pair_difference = (
        torch.mean(
            torch.abs(pair_1 - pair_2)
        ).item()
    )

    print()
    print(
        "Pair matching sensitivity :",
        pair_difference
    )

    assert pair_difference > 1e-7

    print(
        "Pair matching sensitivity : PASS"
    )

    # -------------------------------------------------------------
    # Final
    # -------------------------------------------------------------

    print()
    print("=" * 70)
    print("CO-ALIGNED FEATURE MAPS TEST COMPLETED")
    print("=" * 70)


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    test_co_aligned_feature_maps()