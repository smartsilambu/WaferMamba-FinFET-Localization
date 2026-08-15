import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# HEATMAP TARGET GENERATOR
# ============================================================

def create_gaussian_heatmap(
    targets,
    height=14,
    width=14,
    sigma=1.5
):
    """
    Convert normalized [X,Y,W,H] targets into
    Gaussian heatmaps.

    targets:
        [B,4]

    Returns:
        heatmap:
        [B,1,H,W]
    """

    device = targets.device
    dtype = targets.dtype

    batch_size = targets.size(0)

    # --------------------------------------------------------
    # Ground truth center
    # --------------------------------------------------------

    x = targets[:, 0].clamp(
        0.0,
        1.0
    )

    y = targets[:, 1].clamp(
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # Convert normalized coordinate to feature-map coordinate
    # --------------------------------------------------------

    center_x = x * (width - 1)

    center_y = y * (height - 1)

    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    grid_y = torch.arange(
        height,
        device=device,
        dtype=dtype
    ).view(
        1,
        height,
        1
    )

    grid_x = torch.arange(
        width,
        device=device,
        dtype=dtype
    ).view(
        1,
        1,
        width
    )

    # --------------------------------------------------------
    # Broadcast centers
    # --------------------------------------------------------

    center_x = center_x.view(
        batch_size,
        1,
        1
    )

    center_y = center_y.view(
        batch_size,
        1,
        1
    )

    # --------------------------------------------------------
    # Gaussian
    # --------------------------------------------------------

    distance = (
        (grid_x - center_x) ** 2
        +
        (grid_y - center_y) ** 2
    )

    heatmap = torch.exp(
        -distance
        /
        (
            2.0 * sigma * sigma
        )
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    heatmap = heatmap / (
        heatmap.sum(
            dim=(1, 2),
            keepdim=True
        )
        + 1e-8
    )

    return heatmap.unsqueeze(1)


# ============================================================
# HEATMAP LOSS
# ============================================================

class HeatmapLoss(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(
        self,
        predicted_heatmap,
        target_heatmap
    ):

        predicted_heatmap = predicted_heatmap.clamp(
            min=1e-8
        )

        target_heatmap = target_heatmap.clamp(
            min=1e-8
        )

        # KL-style spatial loss

        loss = (
            target_heatmap
            *
            (
                torch.log(
                    target_heatmap
                )
                -
                torch.log(
                    predicted_heatmap
                )
            )
        ).sum(
            dim=(1, 2, 3)
        )

        return loss.mean()


# ============================================================
# BOX LOSS
# ============================================================

class BoxLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.loss = nn.SmoothL1Loss()

    def forward(
        self,
        prediction,
        target
    ):

        return self.loss(
            prediction,
            target
        )


# ============================================================
# COMBINED LOSS
# ============================================================

class WaferMambaLoss(nn.Module):

    def __init__(
        self,
        heatmap_weight=2.0,
        box_weight=1.0
    ):

        super().__init__()

        self.heatmap_weight = heatmap_weight

        self.box_weight = box_weight

        self.heatmap_loss = HeatmapLoss()

        self.box_loss = BoxLoss()

    def forward(
        self,
        prediction,
        target,
        matching_map
    ):

        # ----------------------------------------------------
        # Ground truth heatmap
        # ----------------------------------------------------

        target_heatmap = create_gaussian_heatmap(
            target,
            height=matching_map.size(2),
            width=matching_map.size(3)
        )

        # ----------------------------------------------------
        # Heatmap loss
        # ----------------------------------------------------

        heatmap_loss = self.heatmap_loss(
            matching_map,
            target_heatmap
        )

        # ----------------------------------------------------
        # Box loss
        # ----------------------------------------------------

        box_loss = self.box_loss(
            prediction,
            target
        )

        # ----------------------------------------------------
        # Total
        # ----------------------------------------------------

        total_loss = (
            self.box_weight * box_loss
            +
            self.heatmap_weight * heatmap_loss
        )

        return {
            "total": total_loss,
            "box": box_loss,
            "heatmap": heatmap_loss
        }


# ============================================================
# TEST
# ============================================================

def test_losses():

    print()
    print("=" * 70)
    print("WAFERMAMBA LOSS TEST")
    print("=" * 70)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    targets = torch.tensor(
        [
            [0.20, 0.30, 0.10, 0.10],
            [0.70, 0.80, 0.10, 0.10],
            [0.50, 0.50, 0.10, 0.10],
            [0.10, 0.90, 0.10, 0.10]
        ],
        dtype=torch.float32,
        device=device
    )

    predicted = torch.rand(
        4,
        4,
        device=device
    )

    predicted = predicted.clamp(
        0.0,
        1.0
    )

    matching_map = torch.rand(
        4,
        1,
        14,
        14,
        device=device
    )

    matching_map = matching_map.flatten(
        start_dim=2
    )

    matching_map = F.softmax(
        matching_map,
        dim=2
    )

    matching_map = matching_map.view(
        4,
        1,
        14,
        14
    )

    # --------------------------------------------------------
    # Target heatmap
    # --------------------------------------------------------

    heatmap = create_gaussian_heatmap(
        targets
    )

    print()
    print(
        "Target shape       :",
        targets.shape
    )

    print(
        "Heatmap shape      :",
        heatmap.shape
    )

    print(
        "Prediction shape   :",
        predicted.shape
    )

    print(
        "Matching map shape :",
        matching_map.shape
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = WaferMambaLoss(
        heatmap_weight=2.0,
        box_weight=1.0
    )

    losses = criterion(
        predicted,
        targets,
        matching_map
    )

    print()
    print(
        "Box loss     :",
        losses["box"].item()
    )

    print(
        "Heatmap loss :",
        losses["heatmap"].item()
    )

    print(
        "Total loss   :",
        losses["total"].item()
    )

    assert heatmap.shape == (
        4,
        1,
        14,
        14
    )

    assert torch.isfinite(
        losses["total"]
    )

    print()
    print(
        "Heatmap target test : PASS"
    )

    print(
        "Loss calculation    : PASS"
    )

    print()
    print("=" * 70)
    print(
        "WAFERMAMBA LOSS TEST COMPLETED"
    )
    print("=" * 70)


if __name__ == "__main__":

    test_losses()