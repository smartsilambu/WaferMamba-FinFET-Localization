import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# FINFET SPATIAL CROSS-CORRELATION MATCHER
# ============================================================

class FinFETFeatureMatcher(nn.Module):
    """
    Spatial cross-correlation matcher.

    Input:
        reference_feature : [B, C, H, W]
        search_feature    : [B, C, H, W]

    Output:
        matching_map      : [B, 1, H, W]

    The matcher preserves the spatial structure of both
    reference and search feature maps.
    """

    def __init__(
        self,
        feature_dim=256,
        projection_dim=128,
        temperature=0.07
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.projection_dim = projection_dim

        # ----------------------------------------------------
        # Reference projection
        # ----------------------------------------------------

        self.reference_projection = nn.Sequential(
            nn.Conv2d(
                feature_dim,
                projection_dim,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(
                projection_dim
            ),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Search projection
        # ----------------------------------------------------

        self.search_projection = nn.Sequential(
            nn.Conv2d(
                feature_dim,
                projection_dim,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(
                projection_dim
            ),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Feature refinement
        # ----------------------------------------------------

        self.reference_refinement = nn.Sequential(
            nn.Conv2d(
                projection_dim,
                projection_dim,
                kernel_size=3,
                padding=1,
                groups=1,
                bias=False
            ),
            nn.BatchNorm2d(
                projection_dim
            ),
            nn.ReLU(inplace=True)
        )

        self.search_refinement = nn.Sequential(
            nn.Conv2d(
                projection_dim,
                projection_dim,
                kernel_size=3,
                padding=1,
                groups=1,
                bias=False
            ),
            nn.BatchNorm2d(
                projection_dim
            ),
            nn.ReLU(inplace=True)
        )

        # ----------------------------------------------------
        # Spatial correlation refinement
        # ----------------------------------------------------

        self.correlation_refinement = nn.Sequential(
            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(
                16
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                16,
                1,
                kernel_size=3,
                padding=1,
                bias=True
            )
        )

        # ----------------------------------------------------
        # Learnable temperature
        # ----------------------------------------------------

        self.log_temperature = nn.Parameter(
            torch.log(
                torch.tensor(
                    temperature,
                    dtype=torch.float32
                )
            )
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        reference_feature,
        search_feature
    ):
        """
        Parameters
        ----------
        reference_feature:
            [B,C,H,W]

        search_feature:
            [B,C,H,W]

        Returns
        -------
        matching_map:
            [B,1,H,W]
        """

        # ----------------------------------------------------
        # Shape validation
        # ----------------------------------------------------

        if reference_feature.ndim != 4:

            raise ValueError(
                "reference_feature must have "
                "shape [B,C,H,W]. "
                f"Got {reference_feature.shape}"
            )

        if search_feature.ndim != 4:

            raise ValueError(
                "search_feature must have "
                "shape [B,C,H,W]. "
                f"Got {search_feature.shape}"
            )

        if (
            reference_feature.shape
            !=
            search_feature.shape
        ):

            raise ValueError(
                "Reference and search feature "
                "shapes must match.\n"
                f"Reference: {reference_feature.shape}\n"
                f"Search:    {search_feature.shape}"
            )

        batch_size = (
            reference_feature.size(0)
        )

        height = (
            reference_feature.size(2)
        )

        width = (
            reference_feature.size(3)
        )

        # ====================================================
        # FEATURE PROJECTION
        # ====================================================

        reference = self.reference_projection(
            reference_feature
        )

        search = self.search_projection(
            search_feature
        )

        # ====================================================
        # FEATURE REFINEMENT
        # ====================================================

        reference = (
            self.reference_refinement(
                reference
            )
        )

        search = (
            self.search_refinement(
                search
            )
        )

        # ====================================================
        # L2 NORMALIZATION
        # ====================================================

        reference = F.normalize(
            reference,
            p=2,
            dim=1,
            eps=1e-8
        )

        search = F.normalize(
            search,
            p=2,
            dim=1,
            eps=1e-8
        )

        # ====================================================
        # FULL SPATIAL CROSS-CORRELATION
        # ====================================================
        #
        # Reference:
        #
        # [B,C,H,W]
        #
        # Search:
        #
        # [B,C,H,W]
        #
        # We compare EVERY reference spatial position
        # against EVERY search spatial position.
        #
        # Result:
        #
        # [B,H_search,W_search,H_reference,W_reference]
        #
        # This preserves spatial information instead of
        # collapsing the reference into one global vector.
        # ====================================================

        reference_flat = reference.flatten(
            start_dim=2
        )

        search_flat = search.flatten(
            start_dim=2
        )

        # reference_flat:
        # [B,C,N]
        #
        # search_flat:
        # [B,C,N]

        reference_flat = reference_flat.transpose(
            1,
            2
        )

        # [B,N,C]

        correlation = torch.bmm(
            search_flat.transpose(
                1,
                2
            ),
            reference_flat.transpose(
                1,
                2
            )
        )

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # correlation shape:
        #
        # [B,N_search,N_reference]
        # ----------------------------------------------------

        # ====================================================
        # BEST REFERENCE MATCH FOR EACH SEARCH LOCATION
        # ====================================================
        #
        # For every search location, find the strongest
        # reference spatial match.
        #
        # [B,N_search,N_reference]
        #            ↓ max over reference
        # [B,N_search]
        # ====================================================

        search_location_score = torch.max(
            correlation,
            dim=2
        ).values

        # ----------------------------------------------------
        # Reshape to spatial map
        # ----------------------------------------------------

        matching_logits = (
            search_location_score.view(
                batch_size,
                1,
                height,
                width
            )
        )

        # ====================================================
        # SPATIAL REFINEMENT
        # ====================================================

        refined_logits = (
            self.correlation_refinement(
                matching_logits
            )
        )

        # Residual connection

        refined_logits = (
            refined_logits
            +
            matching_logits
        )

        # ====================================================
        # TEMPERATURE
        # ====================================================

        temperature = torch.exp(
            self.log_temperature
        ).clamp(
            min=0.01,
            max=2.0
        )

        # ====================================================
        # SPATIAL SOFTMAX
        # ====================================================

        flat_logits = refined_logits.view(
            batch_size,
            -1
        )

        flat_logits = (
            flat_logits
            /
            temperature
        )

        matching_map = F.softmax(
            flat_logits,
            dim=1
        )

        matching_map = matching_map.view(
            batch_size,
            1,
            height,
            width
        )

        return matching_map


# ============================================================
# SPATIAL STATISTICS
# ============================================================

def calculate_spatial_statistics(
    matching_map
):

    batch_size = (
        matching_map.size(0)
    )

    height = (
        matching_map.size(2)
    )

    width = (
        matching_map.size(3)
    )

    flat = matching_map.view(
        batch_size,
        -1
    )

    # --------------------------------------------------------
    # Peak
    # --------------------------------------------------------

    peak_values, peak_indices = torch.max(
        flat,
        dim=1
    )

    peak_y = (
        peak_indices
        //
        width
    )

    peak_x = (
        peak_indices
        %
        width
    )

    # --------------------------------------------------------
    # Probability sum
    # --------------------------------------------------------

    probability_sum = flat.sum(
        dim=1
    )

    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    entropy = -(
        flat
        *
        torch.log(
            flat.clamp(
                min=1e-8
            )
        )
    ).sum(
        dim=1
    )

    return {
        "peak_x": peak_x,
        "peak_y": peak_y,
        "peak_value": peak_values,
        "probability_sum": probability_sum,
        "entropy": entropy
    }


# ============================================================
# TEST
# ============================================================

def test_feature_matching():

    print()
    print("=" * 70)
    print(
        "FINFET SPATIAL CROSS-CORRELATION MATCHER TEST"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    batch_size = 4
    channels = 256
    height = 14
    width = 14

    # --------------------------------------------------------
    # Dummy features
    # --------------------------------------------------------

    reference_feature = torch.randn(
        batch_size,
        channels,
        height,
        width,
        device=device
    )

    search_feature = torch.randn(
        batch_size,
        channels,
        height,
        width,
        device=device
    )

    print()
    print(
        "Reference feature :",
        reference_feature.shape
    )

    print(
        "Search feature    :",
        search_feature.shape
    )

    # --------------------------------------------------------
    # Matcher
    # --------------------------------------------------------

    matcher = FinFETFeatureMatcher(
        feature_dim=256,
        projection_dim=128,
        temperature=0.07
    ).to(
        device
    )

    matcher.eval()

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    with torch.no_grad():

        matching_map = matcher(
            reference_feature,
            search_feature
        )

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    print()
    print(
        "Matching map      :",
        matching_map.shape
    )

    expected_shape = (
        batch_size,
        1,
        height,
        width
    )

    print(
        "Expected shape    :",
        expected_shape
    )

    assert (
        matching_map.shape
        ==
        expected_shape
    )

    print()
    print(
        "Output shape test : PASS"
    )

    # ========================================================
    # RANGE
    # ========================================================

    minimum = (
        matching_map.min()
        .item()
    )

    maximum = (
        matching_map.max()
        .item()
    )

    mean_value = (
        matching_map.mean()
        .item()
    )

    print()
    print(
        "Minimum value     :",
        minimum
    )

    print(
        "Maximum value     :",
        maximum
    )

    print(
        "Mean value        :",
        mean_value
    )

    assert minimum >= 0.0
    assert maximum <= 1.0

    print(
        "Probability range test : PASS"
    )

    # ========================================================
    # NORMALIZATION
    # ========================================================

    statistics = (
        calculate_spatial_statistics(
            matching_map
        )
    )

    print()
    print(
        "Spatial probability sum:"
    )

    print(
        statistics[
            "probability_sum"
        ]
    )

    assert torch.allclose(
        statistics[
            "probability_sum"
        ],
        torch.ones_like(
            statistics[
                "probability_sum"
            ]
        ),
        atol=1e-5
    )

    print(
        "Spatial normalization test : PASS"
    )

    # ========================================================
    # PEAK
    # ========================================================

    print()
    print(
        "Peak positions:"
    )

    for index in range(
        batch_size
    ):

        x = statistics[
            "peak_x"
        ][index].item()

        y = statistics[
            "peak_y"
        ][index].item()

        value = statistics[
            "peak_value"
        ][index].item()

        print(
            f"Sample {index + 1}: "
            f"X={x}, "
            f"Y={y}, "
            f"Probability={value:.6f}"
        )

    # ========================================================
    # ENTROPY
    # ========================================================

    print()
    print(
        "Spatial entropy:"
    )

    print(
        statistics[
            "entropy"
        ]
    )

    # ========================================================
    # TEMPERATURE
    # ========================================================

    print()
    print(
        "Initial temperature :",
        torch.exp(
            matcher.log_temperature
        ).item()
    )

    # ========================================================
    # PARAMETERS
    # ========================================================

    parameter_count = sum(
        parameter.numel()
        for parameter in matcher.parameters()
    )

    print()
    print(
        "Matcher parameters :",
        f"{parameter_count:,}"
    )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 70)
    print(
        "SPATIAL CROSS-CORRELATION TEST : PASS"
    )
    print("=" * 70)

    print()
    print(
        "FEATURE MATCHING TEST COMPLETED"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    test_feature_matching()