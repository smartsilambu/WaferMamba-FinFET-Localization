import torch
import torch.nn as nn


# ============================================================
# FINFET IMAGE ENCODER
# ============================================================

class FinFETEncoder(nn.Module):

    def __init__(self, feature_dim=256):

        super().__init__()

        # ----------------------------------------------------
        # CNN Feature Extractor
        # Input:
        #   [B, 1, 224, 224]
        #
        # Output:
        #   [B, 256, 14, 14]
        # ----------------------------------------------------

        self.backbone = nn.Sequential(

            # Block 1
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            # 224 -> 112


            # Block 2
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            # 112 -> 56


            # Block 3
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True),

            # 56 -> 28


            # Block 4
            nn.Conv2d(
                in_channels=128,
                out_channels=feature_dim,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(feature_dim),

            nn.ReLU(inplace=True),

            # 28 -> 14
        )


        # ----------------------------------------------------
        # Feature Projection
        # ----------------------------------------------------

        self.projection = nn.Sequential(

            nn.Conv2d(
                feature_dim,
                feature_dim,
                kernel_size=1
            ),

            nn.BatchNorm2d(
                feature_dim
            ),

            nn.ReLU(inplace=True)
        )


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        # ----------------------------------------------------
        # CNN features
        # ----------------------------------------------------

        x = self.backbone(x)

        # ----------------------------------------------------
        # Projection
        # ----------------------------------------------------

        x = self.projection(x)

        return x


# ============================================================
# ENCODER TEST
# ============================================================

def test_encoder():

    print()
    print("=" * 65)
    print("FINFET ENCODER TEST")
    print("=" * 65)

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
    # Create encoder
    # --------------------------------------------------------

    encoder = FinFETEncoder(
        feature_dim=256
    )

    encoder = encoder.to(
        device
    )

    # --------------------------------------------------------
    # Dummy input
    #
    # Same shape produced by dataset.py
    # --------------------------------------------------------

    dummy_image = torch.randn(
        4,
        1,
        224,
        224
    ).to(
        device
    )

    print(
        "Input shape :",
        dummy_image.shape
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with torch.no_grad():

        feature = encoder(
            dummy_image
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print(
        "Feature shape :",
        feature.shape
    )

    # --------------------------------------------------------
    # Expected
    # --------------------------------------------------------

    expected = (
        4,
        256,
        14,
        14
    )

    print(
        "Expected      :",
        expected
    )

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

    if tuple(feature.shape) != expected:

        raise RuntimeError(
            "\nEncoder output shape incorrect.\n"
            f"Expected: {expected}\n"
            f"Got     : {tuple(feature.shape)}"
        )

    print()
    print(
        "Reference/Search encoder test : PASS"
    )

    print()
    print("=" * 65)
    print(
        "ENCODER TEST COMPLETED SUCCESSFULLY"
    )
    print("=" * 65)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    test_encoder()