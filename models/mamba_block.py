import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# FINFET MAMBA-STYLE SEQUENCE BLOCK
# ============================================================

class FinFETMambaBlock(nn.Module):

    def __init__(
        self,
        input_channels=1,
        d_model=128,
        dropout=0.1
    ):

        super().__init__()

        self.input_channels = input_channels
        self.d_model = d_model

        # ----------------------------------------------------
        # Input projection
        #
        # [B, 196, 1]
        #       ↓
        # [B, 196, 128]
        # ----------------------------------------------------

        self.input_projection = nn.Linear(
            input_channels,
            d_model
        )

        # ----------------------------------------------------
        # Normalization
        # ----------------------------------------------------

        self.norm1 = nn.LayerNorm(
            d_model
        )

        # ----------------------------------------------------
        # Mamba-style gating
        # ----------------------------------------------------

        self.gate = nn.Sequential(

            nn.Linear(
                d_model,
                d_model
            ),

            nn.SiLU(),

            nn.Linear(
                d_model,
                d_model
            ),

            nn.Sigmoid()
        )

        # ----------------------------------------------------
        # Sequence mixing
        #
        # Depth-wise 1D convolution processes neighbouring
        # spatial positions in the flattened 14x14 map.
        # ----------------------------------------------------

        self.sequence_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=5,
            padding=2,
            groups=d_model
        )

        # ----------------------------------------------------
        # State-style projection
        # ----------------------------------------------------

        self.state_projection = nn.Sequential(

            nn.Linear(
                d_model,
                d_model
            ),

            nn.SiLU(),

            nn.Linear(
                d_model,
                d_model
            )
        )

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        self.output_projection = nn.Linear(
            d_model,
            d_model
        )

        # ----------------------------------------------------
        # Dropout
        # ----------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )

        # ----------------------------------------------------
        # Second normalization
        # ----------------------------------------------------

        self.norm2 = nn.LayerNorm(
            d_model
        )

        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        self.ffn = nn.Sequential(

            nn.Linear(
                d_model,
                d_model * 2
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                d_model * 2,
                d_model
            )
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        matching_map
    ):

        # ----------------------------------------------------
        # Input check
        #
        # Expected:
        # [B, 1, 14, 14]
        # ----------------------------------------------------

        if matching_map.ndim != 4:

            raise ValueError(
                "\nExpected matching map "
                "with shape [B,C,H,W].\n"
                f"Got: {matching_map.shape}"
            )

        batch_size = (
            matching_map.shape[0]
        )

        channels = (
            matching_map.shape[1]
        )

        height = (
            matching_map.shape[2]
        )

        width = (
            matching_map.shape[3]
        )

        if channels != self.input_channels:

            raise ValueError(
                "\nIncorrect number of input channels.\n"
                f"Expected: {self.input_channels}\n"
                f"Got     : {channels}"
            )

        # ----------------------------------------------------
        # Convert spatial map to sequence
        #
        # [B,1,14,14]
        #
        # -> [B,1,196]
        #
        # -> [B,196,1]
        # ----------------------------------------------------

        sequence = (
            matching_map
            .flatten(
                start_dim=2
            )
            .transpose(
                1,
                2
            )
        )

        # ----------------------------------------------------
        # Input projection
        #
        # [B,196,1]
        # -> [B,196,128]
        # ----------------------------------------------------

        sequence = (
            self.input_projection(
                sequence
            )
        )

        # ----------------------------------------------------
        # Residual
        # ----------------------------------------------------

        residual = sequence

        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        sequence = (
            self.norm1(
                sequence
            )
        )

        # ----------------------------------------------------
        # Gating
        # ----------------------------------------------------

        gate = (
            self.gate(
                sequence
            )
        )

        # ----------------------------------------------------
        # Conv1D sequence mixing
        #
        # Conv1D expects:
        # [B,C,L]
        #
        # Current:
        # [B,L,C]
        #
        # Therefore transpose.
        # ----------------------------------------------------

        sequence_conv_input = (
            sequence.transpose(
                1,
                2
            )
        )

        sequence_conv = (
            self.sequence_conv(
                sequence_conv_input
            )
        )

        sequence_conv = (
            sequence_conv.transpose(
                1,
                2
            )
        )

        sequence_conv = F.silu(
            sequence_conv
        )

        # ----------------------------------------------------
        # State-style transformation
        # ----------------------------------------------------

        state = (
            self.state_projection(
                sequence_conv
            )
        )

        # ----------------------------------------------------
        # Apply gate
        # ----------------------------------------------------

        sequence = (
            state
            *
            gate
        )

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        sequence = (
            self.output_projection(
                sequence
            )
        )

        sequence = (
            self.dropout(
                sequence
            )
        )

        # ----------------------------------------------------
        # Residual connection
        # ----------------------------------------------------

        sequence = (
            residual
            +
            sequence
        )

        # ----------------------------------------------------
        # FFN block
        # ----------------------------------------------------

        ffn_input = (
            self.norm2(
                sequence
            )
        )

        ffn_output = (
            self.ffn(
                ffn_input
            )
        )

        # ----------------------------------------------------
        # Second residual
        # ----------------------------------------------------

        sequence = (
            sequence
            +
            ffn_output
        )

        return sequence


# ============================================================
# MAMBA BLOCK TEST
# ============================================================

def test_mamba_block():

    print()
    print("=" * 70)
    print(
        "FINFET MAMBA-STYLE BLOCK TEST"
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
    # Create model
    # --------------------------------------------------------

    model = FinFETMambaBlock(
        input_channels=1,
        d_model=128,
        dropout=0.1
    )

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Dummy matching map
    #
    # Output from feature_matching.py:
    #
    # [4,1,14,14]
    # --------------------------------------------------------

    matching_map = torch.rand(
        4,
        1,
        14,
        14
    ).to(
        device
    )

    print()
    print(
        "Input matching map :",
        matching_map.shape
    )

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            matching_map
        )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    print(
        "Output sequence    :",
        output.shape
    )

    # --------------------------------------------------------
    # Expected
    #
    # 14 x 14 = 196 positions
    #
    # [B,196,128]
    # --------------------------------------------------------

    expected_shape = (
        4,
        196,
        128
    )

    print(
        "Expected shape     :",
        expected_shape
    )

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

    if tuple(
        output.shape
    ) != expected_shape:

        raise RuntimeError(
            "\nIncorrect Mamba block output.\n"
            f"Expected: {expected_shape}\n"
            f"Got     : {tuple(output.shape)}"
        )

    # --------------------------------------------------------
    # Check NaN
    # --------------------------------------------------------

    if torch.isnan(
        output
    ).any():

        raise RuntimeError(
            "Output contains NaN values."
        )

    # --------------------------------------------------------
    # Check Inf
    # --------------------------------------------------------

    if torch.isinf(
        output
    ).any():

        raise RuntimeError(
            "Output contains Inf values."
        )

    print()
    print(
        "Input  : [4, 1, 14, 14]"
    )

    print(
        "Output : [4, 196, 128]"
    )

    print()
    print(
        "Mamba block test : PASS"
    )

    print()
    print("=" * 70)
    print(
        "MAMBA BLOCK TEST COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    test_mamba_block()