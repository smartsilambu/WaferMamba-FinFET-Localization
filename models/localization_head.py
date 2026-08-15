# ================================================================
# WAFERMAMBA FINFET LOCALIZATION HEAD
# ================================================================
#
# Input:
#   reference_feature : [B, C, H, W]
#   search_feature    : [B, C, H, W]
#   matching_map      : [B, 1, H, W]
#
# Output:
#   bbox              : [B, 4]
#
# bbox = [x, y, width, height]
# values are normalized to [0, 1]
# ================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# MAMBA-STYLE SEQUENCE BLOCK
# ================================================================

class MambaStyleBlock(nn.Module):

    def __init__(self, dim=128, expansion=2, dropout=0.1):
        super().__init__()

        hidden_dim = dim * expansion

        self.norm = nn.LayerNorm(dim)

        self.input_projection = nn.Linear(
            dim,
            hidden_dim
        )

        self.gate = nn.Linear(
            dim,
            hidden_dim
        )

        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim
        )

        self.output_projection = nn.Linear(
            hidden_dim,
            dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x:
            [B, N, D]
        """

        residual = x

        x = self.norm(x)

        value = self.input_projection(x)
        gate = torch.sigmoid(self.gate(x))

        # [B,N,D] -> [B,D,N]
        value = value.transpose(1, 2)

        value = self.depthwise(value)

        # [B,D,N] -> [B,N,D]
        value = value.transpose(1, 2)

        value = F.silu(value)

        value = value * gate

        value = self.output_projection(value)

        value = self.dropout(value)

        return residual + value


# ================================================================
# LOCALIZATION HEAD
# ================================================================

class LocalizationHead(nn.Module):

    def __init__(
        self,
        in_channels=256,
        mamba_dim=128,
        bbox_dim=4,
        dropout=0.1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.mamba_dim = mamba_dim
        self.bbox_dim = bbox_dim

        # --------------------------------------------------------
        # Feature fusion
        # reference + search
        # --------------------------------------------------------

        self.feature_fusion = nn.Sequential(

            nn.Conv2d(
                in_channels * 2,
                in_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(in_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(in_channels),

            nn.ReLU(inplace=True)
        )

        # --------------------------------------------------------
        # Matching-map attention
        # --------------------------------------------------------

        self.matching_attention = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                1,
                kernel_size=1
            ),

            nn.Sigmoid()
        )

        # --------------------------------------------------------
        # IMPORTANT FIX
        #
        # Spatial pooled feature is 256-D.
        #
        # Previous error:
        # LayerNorm(128) received 256-D.
        #
        # We explicitly project:
        #
        # 256 -> 128
        # --------------------------------------------------------

        self.sequence_projection = nn.Sequential(

            nn.Linear(
                in_channels,
                mamba_dim
            ),

            nn.LayerNorm(mamba_dim),

            nn.GELU()
        )

        # --------------------------------------------------------
        # Mamba-style sequence blocks
        # --------------------------------------------------------

        self.mamba_block1 = MambaStyleBlock(
            dim=mamba_dim,
            expansion=2,
            dropout=dropout
        )

        self.mamba_block2 = MambaStyleBlock(
            dim=mamba_dim,
            expansion=2,
            dropout=dropout
        )

        # --------------------------------------------------------
        # Feature normalization
        # --------------------------------------------------------

        self.feature_norm = nn.LayerNorm(
            mamba_dim
        )

        # --------------------------------------------------------
        # BBox regression head
        # --------------------------------------------------------

        self.bbox_head = nn.Sequential(

            nn.Linear(
                mamba_dim,
                128
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                64
            ),

            nn.GELU(),

            nn.Linear(
                64,
                bbox_dim
            ),

            nn.Sigmoid()
        )

        # --------------------------------------------------------
        # Initialize
        # --------------------------------------------------------

        self._initialize_weights()

    # ============================================================
    # WEIGHT INITIALIZATION
    # ============================================================

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(
        self,
        reference_feature,
        search_feature,
        matching_map
    ):

        # --------------------------------------------------------
        # Validate inputs
        # --------------------------------------------------------

        if reference_feature.dim() != 4:
            raise ValueError(
                "reference_feature must be [B,C,H,W], "
                f"got {reference_feature.shape}"
            )

        if search_feature.dim() != 4:
            raise ValueError(
                "search_feature must be [B,C,H,W], "
                f"got {search_feature.shape}"
            )

        if matching_map.dim() != 4:
            raise ValueError(
                "matching_map must be [B,1,H,W], "
                f"got {matching_map.shape}"
            )

        B, C, H, W = search_feature.shape

        # --------------------------------------------------------
        # Channel validation
        # --------------------------------------------------------

        if C != self.in_channels:

            raise ValueError(
                f"Expected {self.in_channels} channels, "
                f"got {C}"
            )

        # --------------------------------------------------------
        # Match spatial dimensions
        # --------------------------------------------------------

        if reference_feature.shape[-2:] != (H, W):

            reference_feature = F.interpolate(
                reference_feature,
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        if matching_map.shape[-2:] != (H, W):

            matching_map = F.interpolate(
                matching_map,
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        # --------------------------------------------------------
        # Feature fusion
        # --------------------------------------------------------

        fused = torch.cat(
            [
                reference_feature,
                search_feature
            ],
            dim=1
        )

        fused = self.feature_fusion(
            fused
        )

        # --------------------------------------------------------
        # Matching attention
        # --------------------------------------------------------

        attention = self.matching_attention(
            matching_map
        )

        # --------------------------------------------------------
        # Apply correlation attention
        # --------------------------------------------------------

        fused = fused * (
            1.0 + attention
        )

        # --------------------------------------------------------
        # Spatial weighted pooling
        # --------------------------------------------------------

        # Normalize heatmap
        weights = matching_map

        weights = torch.clamp(
            weights,
            min=0.0
        )

        # Prevent zero denominator
        denominator = weights.sum(
            dim=(2, 3),
            keepdim=True
        ).clamp_min(1e-6)

        weights = weights / denominator

        # Weighted spatial pooling
        pooled = (
            fused * weights
        ).sum(
            dim=(2, 3)
        )

        # --------------------------------------------------------
        # pooled shape:
        #
        # [B,256]
        #
        # IMPORTANT:
        # Convert 256 -> 128 BEFORE LayerNorm(128)
        # --------------------------------------------------------

        sequence_feature = self.sequence_projection(
            pooled
        )

        # --------------------------------------------------------
        # Convert to sequence
        #
        # [B,128]
        # ->
        # [B,1,128]
        # --------------------------------------------------------

        sequence = sequence_feature.unsqueeze(1)

        # --------------------------------------------------------
        # Mamba-style processing
        # --------------------------------------------------------

        sequence = self.mamba_block1(
            sequence
        )

        sequence = self.mamba_block2(
            sequence
        )

        # --------------------------------------------------------
        # Sequence normalization
        # --------------------------------------------------------

        sequence = self.feature_norm(
            sequence
        )

        # --------------------------------------------------------
        # Remove sequence dimension
        #
        # [B,1,128]
        # ->
        # [B,128]
        # --------------------------------------------------------

        feature = sequence[:, 0, :]

        # --------------------------------------------------------
        # BBox prediction
        # --------------------------------------------------------

        bbox = self.bbox_head(
            feature
        )

        # --------------------------------------------------------
        # Safety
        # --------------------------------------------------------

        bbox = torch.clamp(
            bbox,
            0.0,
            1.0
        )

        return bbox


# ================================================================
# ALIAS
# ================================================================

FinFETLocalizationHead = LocalizationHead


# ================================================================
# SELF TEST
# ================================================================

def test_localization_head():

    print("=" * 70)
    print("WAFERMAMBA LOCALIZATION HEAD TEST")
    print("=" * 70)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print()
    print("Device :", device)

    # ------------------------------------------------------------
    # Create model
    # ------------------------------------------------------------

    model = LocalizationHead(
        in_channels=256,
        mamba_dim=128,
        bbox_dim=4
    ).to(device)

    model.eval()

    # ------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Total parameters     :",
        total_params
    )

    print(
        "Trainable parameters :",
        trainable_params
    )

    # ------------------------------------------------------------
    # Dummy inputs
    # ------------------------------------------------------------

    reference = torch.randn(
        2,
        256,
        14,
        14,
        device=device,
        requires_grad=True
    )

    search = torch.randn(
        2,
        256,
        14,
        14,
        device=device,
        requires_grad=True
    )

    matching = torch.rand(
        2,
        1,
        14,
        14,
        device=device,
        requires_grad=True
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

    print(
        "Matching input  :",
        matching.shape
    )

    # ------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------

    with torch.no_grad():

        output = model(
            reference,
            search,
            matching
        )

    print()
    print(
        "Output shape    :",
        output.shape
    )

    # ------------------------------------------------------------
    # Shape test
    # ------------------------------------------------------------

    assert output.shape == (
        2,
        4
    )

    print(
        "Output shape    : PASS"
    )

    # ------------------------------------------------------------
    # Finite test
    # ------------------------------------------------------------

    assert torch.isfinite(
        output
    ).all()

    print(
        "Finite output   : PASS"
    )

    # ------------------------------------------------------------
    # Range test
    # ------------------------------------------------------------

    assert (
        output.min() >= 0.0
        and
        output.max() <= 1.0
    )

    print(
        "Output range    : PASS"
    )

    # ------------------------------------------------------------
    # Gradient test
    # ------------------------------------------------------------

    model.train()

    output = model(
        reference,
        search,
        matching
    )

    loss = output.mean()

    loss.backward()

    reference_grad = (
        reference.grad.abs().mean().item()
    )

    search_grad = (
        search.grad.abs().mean().item()
    )

    matching_grad = (
        matching.grad.abs().mean().item()
    )

    print()
    print(
        "Reference gradient :",
        reference_grad
    )

    print(
        "Search gradient    :",
        search_grad
    )

    print(
        "Matching gradient  :",
        matching_grad
    )

    assert reference_grad > 0
    assert search_grad > 0
    assert matching_grad > 0

    print(
        "Gradient flow      : PASS"
    )

    # ------------------------------------------------------------
    # Batch-size-1 test
    #
    # Important because previous pipeline had BatchNorm failure.
    # ------------------------------------------------------------

    model.eval()

    with torch.no_grad():

        reference_1 = torch.randn(
            1,
            256,
            14,
            14,
            device=device
        )

        search_1 = torch.randn(
            1,
            256,
            14,
            14,
            device=device
        )

        matching_1 = torch.rand(
            1,
            1,
            14,
            14,
            device=device
        )

        output_1 = model(
            reference_1,
            search_1,
            matching_1
        )

    print()
    print(
        "Batch-1 output  :",
        output_1.shape
    )

    assert output_1.shape == (
        1,
        4
    )

    print(
        "Batch-1 test    : PASS"
    )

    print()
    print("=" * 70)
    print(
        "LOCALIZATION HEAD TEST COMPLETED"
    )
    print("=" * 70)


# ================================================================
# MAIN
# ================================================================

if __name__ == "__main__":

    try:

        test_localization_head()

    except Exception as e:

        print()
        print("=" * 70)
        print("LOCALIZATION HEAD TEST FAILED")
        print("=" * 70)

        print()
        print(
            "Error type :",
            type(e).__name__
        )

        print(
            "Error      :",
            str(e)
        )

        raise