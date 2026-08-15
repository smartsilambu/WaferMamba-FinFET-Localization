"""
WaferMamba
FinFET Heatmap Spatial Diagnosis

Purpose
-------
Diagnose whether the trained WaferMamba model is actually
learning spatial localization from the matching heatmap.

Checks:
    1. Dataset loading
    2. Checkpoint loading
    3. Model output shapes
    4. Matching-map probability range
    5. Spatial probability normalization
    6. Heatmap peak location
    7. Ground-truth heatmap cell
    8. Peak localization accuracy
    9. Heatmap entropy
   10. Heatmap concentration
   11. Prediction-vs-target spatial statistics
   12. Save diagnostic JSON
   13. Save heatmap visualization images
"""

# ============================================================
# IMPORTS
# ============================================================

import sys
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# PROJECT IMPORTS
# ============================================================

try:

    from dataset import create_dataloader

except Exception as error:

    raise ImportError(
        "\nCould not import create_dataloader from dataset.py\n"
        f"Project root : {PROJECT_ROOT}\n"
        f"Expected file: {PROJECT_ROOT / 'dataset.py'}\n"
        f"Original error: {error}"
    ) from error


try:

    from models.wafermamba_model import WaferMambaFinFET

except Exception as error:

    raise ImportError(
        "\nCould not import WaferMambaFinFET.\n"
        f"Expected file:\n"
        f"{PROJECT_ROOT / 'models' / 'wafermamba_model.py'}\n"
        f"Original error: {error}"
    ) from error


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 16

NUM_WORKERS = 0

IMAGE_SIZE = 224

HEATMAP_SIZE = 14

NUM_VISUALIZATIONS = 20

IOU_CELL_RADIUS = 0

# ------------------------------------------------------------
# Checkpoint
# ------------------------------------------------------------

CHECKPOINT_CANDIDATES = [

    PROJECT_ROOT
    / "checkpoints"
    / "best"
    / "best_model.pth",

    PROJECT_ROOT
    / "checkpoints"
    / "best_model.pth",

    PROJECT_ROOT
    / "checkpoints"
    / "last"
    / "last_model.pth",

    PROJECT_ROOT
    / "checkpoints"
    / "last_model.pth",
]

# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "heatmap_diagnosis"
)

VISUALIZATION_DIR = (
    RESULTS_DIR
    / "visualizations"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_FILE = (
    RESULTS_DIR
    / "heatmap_diagnosis.json"
)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# PRINT HEADER
# ============================================================

def print_header():

    print()
    print("=" * 70)
    print(
        "WAFERMAMBA HEATMAP SPATIAL DIAGNOSIS"
    )
    print("=" * 70)

    print()

    print(
        "Project root :",
        PROJECT_ROOT
    )

    print(
        "Device       :",
        DEVICE
    )

    print(
        "Batch size   :",
        BATCH_SIZE
    )

    print(
        "Heatmap size :",
        f"{HEATMAP_SIZE} x {HEATMAP_SIZE}"
    )


# ============================================================
# FIND CHECKPOINT
# ============================================================

def find_checkpoint():

    for path in CHECKPOINT_CANDIDATES:

        if path.exists():

            return path

    print()

    print(
        "Checked checkpoint locations:"
    )

    for path in CHECKPOINT_CANDIDATES:

        print(
            "  ",
            path
        )

    raise FileNotFoundError(
        "\nNo WaferMamba checkpoint found.\n"
        "Run train.py first."
    )


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    checkpoint_path = find_checkpoint()

    print()

    print(
        "Checkpoint:",
        checkpoint_path
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = WaferMambaFinFET(
        feature_dim=256,
        d_model=128
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Checkpoint dictionary
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and
        "model_state_dict" in checkpoint
    ):

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

        print()

        print(
            "Checkpoint epoch :",
            checkpoint.get(
                "epoch",
                "N/A"
            )
        )

        print(
            "Validation loss   :",
            checkpoint.get(
                "validation_loss",
                "N/A"
            )
        )

        print(
            "Training loss     :",
            checkpoint.get(
                "training_loss",
                "N/A"
            )
        )

    else:

        state_dict = checkpoint

    # --------------------------------------------------------
    # Load state dict
    # --------------------------------------------------------

    missing_keys, unexpected_keys = (
        model.load_state_dict(
            state_dict,
            strict=False
        )
    )

    print()

    print(
        "Missing keys    :",
        len(missing_keys)
    )

    print(
        "Unexpected keys :",
        len(unexpected_keys)
    )

    if len(missing_keys) > 0:

        print()

        print(
            "Missing keys:"
        )

        for key in missing_keys:

            print(
                "  ",
                key
            )

    if len(unexpected_keys) > 0:

        print()

        print(
            "Unexpected keys:"
        )

        for key in unexpected_keys:

            print(
                "  ",
                key
            )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    model.to(
        DEVICE
    )

    model.eval()

    print()

    print(
        "Model loaded successfully."
    )

    return model, checkpoint_path


# ============================================================
# CREATE TEST DATASET
# ============================================================

def create_test_loader():

    print()

    print("=" * 70)
    print(
        "CREATING TEST DATASET"
    )
    print("=" * 70)

    try:

        loader = create_dataloader(
            split="test",
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS
        )

    except Exception as error:

        raise RuntimeError(
            "\nDataset creation failed.\n\n"
            "The correct dataset call is:\n"
            "create_dataloader(\n"
            "    split='test',\n"
            "    batch_size=16,\n"
            "    shuffle=False,\n"
            "    num_workers=0\n"
            ")\n\n"
            f"Original error:\n{error}"
        ) from error

    sample_count = len(
        loader.dataset
    )

    print()

    print(
        "Dataset class :",
        loader.dataset.__class__.__name__
    )

    print(
        "Dataset module:",
        loader.dataset.__class__.__module__
    )

    print(
        "Test samples  :",
        sample_count
    )

    if sample_count != 750:

        raise RuntimeError(
            "\nExpected 750 test samples "
            f"but found {sample_count}."
        )

    print(
        "Test dataset : 750 OK"
    )

    return loader


# ============================================================
# EXTRACT MODEL OUTPUT
# ============================================================

def extract_matching_map(output):

    if isinstance(output, dict):

        possible_keys = [

            "matching_map",

            "heatmap",

            "match_map",

            "spatial_probability",

            "probability_map",

        ]

        for key in possible_keys:

            if key in output:

                return output[key]

        raise KeyError(
            "\nModel output dictionary does not "
            "contain a matching-map key.\n\n"
            f"Available keys:\n"
            f"{list(output.keys())}"
        )

    if isinstance(output, (tuple, list)):

        for item in output:

            if not torch.is_tensor(item):

                continue

            if item.ndim == 4:

                if (
                    item.shape[1] == 1
                    and
                    item.shape[2] == HEATMAP_SIZE
                    and
                    item.shape[3] == HEATMAP_SIZE
                ):

                    return item

    raise RuntimeError(
        "\nCould not find matching heatmap "
        "inside model output."
    )


# ============================================================
# EXTRACT PREDICTION
# ============================================================

def extract_prediction(output):

    if isinstance(output, dict):

        if "prediction" in output:

            return output[
                "prediction"
            ]

        possible_keys = [

            "predictions",

            "box",

            "bbox",

            "localization",

        ]

        for key in possible_keys:

            if key in output:

                return output[key]

    if isinstance(output, (tuple, list)):

        for item in output:

            if not torch.is_tensor(item):

                continue

            if (
                item.ndim == 2
                and
                item.shape[1] == 4
            ):

                return item

    raise RuntimeError(
        "\nCould not find prediction "
        "[X,Y,W,H] in model output."
    )


# ============================================================
# GROUND TRUTH HEATMAP CELL
# ============================================================

def target_center_cell(
    target
):

    """
    Target format:

        [x, y, width, height]

    Values are normalized 0..1.

    Heatmap location represents the
    center of the target bounding box.
    """

    center_x = (
        target[:, 0]
        +
        target[:, 2] / 2.0
    )

    center_y = (
        target[:, 1]
        +
        target[:, 3] / 2.0
    )

    cell_x = torch.floor(
        center_x
        *
        HEATMAP_SIZE
    ).long()

    cell_y = torch.floor(
        center_y
        *
        HEATMAP_SIZE
    ).long()

    cell_x = torch.clamp(
        cell_x,
        0,
        HEATMAP_SIZE - 1
    )

    cell_y = torch.clamp(
        cell_y,
        0,
        HEATMAP_SIZE - 1
    )

    return (
        cell_x,
        cell_y
    )


# ============================================================
# HEATMAP ENTROPY
# ============================================================

def calculate_entropy(
    probability
):

    """
    probability:
        [N,H,W]
    """

    probability = torch.clamp(
        probability,
        min=1e-12
    )

    entropy = -torch.sum(
        probability
        *
        torch.log(
            probability
        ),
        dim=(1, 2)
    )

    return entropy


# ============================================================
# NORMALIZED ENTROPY
# ============================================================

def calculate_normalized_entropy(
    probability
):

    entropy = calculate_entropy(
        probability
    )

    maximum_entropy = math.log(
        probability.shape[-1]
        *
        probability.shape[-2]
    )

    return (
        entropy
        /
        maximum_entropy
    )


# ============================================================
# HEATMAP CONCENTRATION
# ============================================================

def calculate_concentration(
    probability
):

    """
    Sum of probabilities in the
    top 3 cells.
    """

    flattened = probability.reshape(
        probability.shape[0],
        -1
    )

    top_values = torch.topk(
        flattened,
        k=3,
        dim=1
    ).values

    concentration = (
        top_values.sum(dim=1)
    )

    return concentration


# ============================================================
# HEATMAP CENTROID
# ============================================================

def calculate_heatmap_centroid(
    probability
):

    batch_size = (
        probability.shape[0]
    )

    height = (
        probability.shape[1]
    )

    width = (
        probability.shape[2]
    )

    y_grid, x_grid = torch.meshgrid(
        torch.arange(
            height,
            device=probability.device,
            dtype=probability.dtype
        ),
        torch.arange(
            width,
            device=probability.device,
            dtype=probability.dtype
        ),
        indexing="ij"
    )

    centroid_x = torch.sum(
        probability
        *
        x_grid,
        dim=(1, 2)
    )

    centroid_y = torch.sum(
        probability
        *
        y_grid,
        dim=(1, 2)
    )

    centroid_x = (
        centroid_x
        /
        (width - 1)
    )

    centroid_y = (
        centroid_y
        /
        (height - 1)
    )

    return torch.stack(
        [
            centroid_x,
            centroid_y
        ],
        dim=1
    )


# ============================================================
# HEATMAP PEAK
# ============================================================

def get_peak(
    probability
):

    batch_size = (
        probability.shape[0]
    )

    flattened = (
        probability.reshape(
            batch_size,
            -1
        )
    )

    peak_probability, peak_index = (
        torch.max(
            flattened,
            dim=1
        )
    )

    peak_y = (
        peak_index
        //
        HEATMAP_SIZE
    )

    peak_x = (
        peak_index
        %
        HEATMAP_SIZE
    )

    return (
        peak_x,
        peak_y,
        peak_probability
    )


# ============================================================
# SAVE HEATMAP IMAGE
# ============================================================

def save_heatmap_image(
    probability,
    target_x,
    target_y,
    peak_x,
    peak_y,
    sample_id
):

    probability = (
        probability
        .detach()
        .cpu()
        .numpy()
    )

    plt.figure(
        figsize=(6, 6)
    )

    plt.imshow(
        probability,
        origin="upper"
    )

    plt.colorbar(
        label="Probability"
    )

    plt.scatter(
        [target_x],
        [target_y],
        marker="x",
        s=100,
        linewidths=3,
        label="Ground Truth"
    )

    plt.scatter(
        [peak_x],
        [peak_y],
        marker="o",
        s=80,
        facecolors="none",
        linewidths=2,
        label="Prediction Peak"
    )

    plt.title(
        f"Sample {sample_id} Heatmap"
    )

    plt.xlabel(
        "X cell"
    )

    plt.ylabel(
        "Y cell"
    )

    plt.legend()

    filename = (
        VISUALIZATION_DIR
        /
        f"heatmap_{sample_id:03d}.png"
    )

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=150
    )

    plt.close()


# ============================================================
# MAIN DIAGNOSIS
# ============================================================

def diagnose(
    model,
    test_loader
):

    print()

    print("=" * 70)
    print(
        "RUNNING SPATIAL HEATMAP DIAGNOSIS"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Accumulators
    # --------------------------------------------------------

    total_samples = 0

    peak_correct = 0

    peak_distance_total = 0.0

    probability_sum_error = 0.0

    entropy_values = []

    normalized_entropy_values = []

    concentration_values = []

    peak_probability_values = []

    prediction_list = []

    target_list = []

    peak_coordinates = []

    target_coordinates = []

    centroid_coordinates = []

    # --------------------------------------------------------
    # First batch diagnostic
    # --------------------------------------------------------

    first_batch_done = False

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.no_grad():

        for batch_number, batch in enumerate(
            test_loader,
            start=1
        ):

            reference = (
                batch["reference"]
                .to(DEVICE)
            )

            search = (
                batch["search"]
                .to(DEVICE)
            )

            target = (
                batch["target"]
                .to(DEVICE)
            )

            # ------------------------------------------------
            # Model
            # ------------------------------------------------

            output = model(
                reference,
                search
            )

            matching_map = (
                extract_matching_map(
                    output
                )
            )

            prediction = (
                extract_prediction(
                    output
                )
            )

            # ------------------------------------------------
            # Shape check
            # ------------------------------------------------

            if matching_map.ndim != 4:

                raise RuntimeError(
                    "\nMatching map must be 4D.\n"
                    f"Received: {matching_map.shape}"
                )

            if (
                matching_map.shape[1] != 1
                or
                matching_map.shape[2] != HEATMAP_SIZE
                or
                matching_map.shape[3] != HEATMAP_SIZE
            ):

                raise RuntimeError(
                    "\nUnexpected heatmap shape.\n"
                    f"Expected: [N,1,{HEATMAP_SIZE},{HEATMAP_SIZE}]\n"
                    f"Received: {matching_map.shape}"
                )

            # ------------------------------------------------
            # Remove channel dimension
            # ------------------------------------------------

            probability = (
                matching_map[:, 0]
            )

            # ------------------------------------------------
            # Probability check
            # ------------------------------------------------

            minimum = (
                probability.min()
                .item()
            )

            maximum = (
                probability.max()
                .item()
            )

            if minimum < -1e-5:

                raise RuntimeError(
                    "\nMatching map contains negative "
                    "probabilities."
                )

            if maximum > 1.00001:

                raise RuntimeError(
                    "\nMatching map contains values "
                    "greater than 1."
                )

            # ------------------------------------------------
            # Spatial normalization
            # ------------------------------------------------

            spatial_sum = (
                probability
                .sum(dim=(1, 2))
            )

            sum_error = torch.abs(
                spatial_sum - 1.0
            )

            probability_sum_error += (
                sum_error.sum().item()
            )

            # ------------------------------------------------
            # Peak
            # ------------------------------------------------

            (
                peak_x,
                peak_y,
                peak_probability
            ) = get_peak(
                probability
            )

            # ------------------------------------------------
            # Target cell
            # ------------------------------------------------

            (
                target_x,
                target_y
            ) = target_center_cell(
                target
            )

            # ------------------------------------------------
            # Peak distance
            # ------------------------------------------------

            dx = (
                peak_x
                -
                target_x
            ).float()

            dy = (
                peak_y
                -
                target_y
            ).float()

            peak_distance = torch.sqrt(
                dx * dx
                +
                dy * dy
            )

            peak_distance_total += (
                peak_distance.sum().item()
            )

            # ------------------------------------------------
            # Exact cell accuracy
            # ------------------------------------------------

            correct = (
                (peak_x == target_x)
                &
                (peak_y == target_y)
            )

            peak_correct += (
                correct.sum().item()
            )

            # ------------------------------------------------
            # Entropy
            # ------------------------------------------------

            entropy = (
                calculate_entropy(
                    probability
                )
            )

            normalized_entropy = (
                calculate_normalized_entropy(
                    probability
                )
            )

            concentration = (
                calculate_concentration(
                    probability
                )
            )

            entropy_values.extend(
                entropy
                .cpu()
                .numpy()
                .tolist()
            )

            normalized_entropy_values.extend(
                normalized_entropy
                .cpu()
                .numpy()
                .tolist()
            )

            concentration_values.extend(
                concentration
                .cpu()
                .numpy()
                .tolist()
            )

            peak_probability_values.extend(
                peak_probability
                .cpu()
                .numpy()
                .tolist()
            )

            # ------------------------------------------------
            # Heatmap centroid
            # ------------------------------------------------

            centroid = (
                calculate_heatmap_centroid(
                    probability
                )
            )

            centroid_coordinates.extend(
                centroid
                .cpu()
                .numpy()
                .tolist()
            )

            # ------------------------------------------------
            # Save predictions / targets
            # ------------------------------------------------

            prediction_list.extend(
                prediction
                .cpu()
                .numpy()
                .tolist()
            )

            target_list.extend(
                target
                .cpu()
                .numpy()
                .tolist()
            )

            # ------------------------------------------------
            # Save coordinates
            # ------------------------------------------------

            for i in range(
                target.shape[0]
            ):

                peak_coordinates.append(
                    [
                        int(
                            peak_x[i]
                            .item()
                        ),
                        int(
                            peak_y[i]
                            .item()
                        )
                    ]
                )

                target_coordinates.append(
                    [
                        int(
                            target_x[i]
                            .item()
                        ),
                        int(
                            target_y[i]
                            .item()
                        )
                    ]
                )

            # ------------------------------------------------
            # First batch
            # ------------------------------------------------

            if not first_batch_done:

                print()

                print(
                    "FIRST BATCH DIAGNOSTIC"
                )

                print(
                    "-" * 70
                )

                print(
                    "Reference shape :",
                    reference.shape
                )

                print(
                    "Search shape    :",
                    search.shape
                )

                print(
                    "Target shape    :",
                    target.shape
                )

                print(
                    "Prediction shape:",
                    prediction.shape
                )

                print(
                    "Matching map    :",
                    matching_map.shape
                )

                print()

                print(
                    "Heatmap minimum :",
                    minimum
                )

                print(
                    "Heatmap maximum :",
                    maximum
                )

                print(
                    "Spatial sum     :",
                    spatial_sum[:4]
                )

                print()

                for i in range(
                    min(
                        4,
                        target.shape[0]
                    )
                ):

                    print(
                        f"Sample {i + 1}: "
                        f"Peak=("
                        f"{peak_x[i].item()},"
                        f"{peak_y[i].item()}"
                        ") "
                        f"Target=("
                        f"{target_x[i].item()},"
                        f"{target_y[i].item()}"
                        ") "
                        f"P="
                        f"{peak_probability[i].item():.6f}"
                    )

                print()

                print(
                    "Entropy:",
                    entropy[:4]
                )

                print(
                    "Normalized entropy:",
                    normalized_entropy[:4]
                )

                print(
                    "Top-3 concentration:",
                    concentration[:4]
                )

                # ------------------------------------------------
                # Save first visualizations
                # ------------------------------------------------

                for i in range(
                    min(
                        NUM_VISUALIZATIONS,
                        target.shape[0]
                    )
                ):

                    save_heatmap_image(
                        probability[i],
                        int(
                            target_x[i].item()
                        ),
                        int(
                            target_y[i].item()
                        ),
                        int(
                            peak_x[i].item()
                        ),
                        int(
                            peak_y[i].item()
                        ),
                        i + 1
                    )

                first_batch_done = True

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            total_samples += (
                target.shape[0]
            )

            if (
                batch_number == 1
                or
                batch_number % 10 == 0
                or
                batch_number == len(
                    test_loader
                )
            ):

                print(
                    f"Batch "
                    f"{batch_number:3d}/"
                    f"{len(test_loader):3d}"
                    " completed"
                )

    # ========================================================
    # FINAL STATISTICS
    # ========================================================

    peak_accuracy = (
        peak_correct
        /
        total_samples
    )

    mean_peak_distance = (
        peak_distance_total
        /
        total_samples
    )

    mean_sum_error = (
        probability_sum_error
        /
        total_samples
    )

    mean_entropy = float(
        np.mean(
            entropy_values
        )
    )

    mean_normalized_entropy = float(
        np.mean(
            normalized_entropy_values
        )
    )

    mean_concentration = float(
        np.mean(
            concentration_values
        )
    )

    mean_peak_probability = float(
        np.mean(
            peak_probability_values
        )
    )

    # ========================================================
    # PREDICTION STATISTICS
    # ========================================================

    prediction_array = np.asarray(
        prediction_list,
        dtype=np.float64
    )

    target_array = np.asarray(
        target_list,
        dtype=np.float64
    )

    prediction_mean = (
        prediction_array.mean(
            axis=0
        )
    )

    target_mean = (
        target_array.mean(
            axis=0
        )
    )

    prediction_std = (
        prediction_array.std(
            axis=0
        )
    )

    target_std = (
        target_array.std(
            axis=0
        )
    )

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================

    print()

    print("=" * 70)
    print(
        "HEATMAP DIAGNOSIS RESULTS"
    )
    print("=" * 70)

    print()

    print(
        "Total samples           :",
        total_samples
    )

    print()

    print(
        "Exact heatmap peak accuracy :",
        f"{peak_accuracy * 100:.2f}%"
    )

    print(
        "Mean peak distance (cells)  :",
        f"{mean_peak_distance:.4f}"
    )

    print(
        "Mean spatial sum error      :",
        f"{mean_sum_error:.8f}"
    )

    print()

    print(
        "Mean entropy               :",
        f"{mean_entropy:.6f}"
    )

    print(
        "Mean normalized entropy    :",
        f"{mean_normalized_entropy:.6f}"
    )

    print(
        "Mean top-3 concentration  :",
        f"{mean_concentration:.6f}"
    )

    print(
        "Mean peak probability     :",
        f"{mean_peak_probability:.6f}"
    )

    print()

    print(
        "Prediction statistics"
    )

    print(
        "-" * 70
    )

    print(
        "Prediction mean:"
    )

    print(
        f"X      : {prediction_mean[0]:.6f}"
    )

    print(
        f"Y      : {prediction_mean[1]:.6f}"
    )

    print(
        f"Width  : {prediction_mean[2]:.6f}"
    )

    print(
        f"Height : {prediction_mean[3]:.6f}"
    )

    print()

    print(
        "Prediction std:"
    )

    print(
        f"X      : {prediction_std[0]:.6f}"
    )

    print(
        f"Y      : {prediction_std[1]:.6f}"
    )

    print(
        f"Width  : {prediction_std[2]:.6f}"
    )

    print(
        f"Height : {prediction_std[3]:.6f}"
    )

    print()

    print(
        "Target std:"
    )

    print(
        f"X      : {target_std[0]:.6f}"
    )

    print(
        f"Y      : {target_std[1]:.6f}"
    )

    print(
        f"Width  : {target_std[2]:.6f}"
    )

    print(
        f"Height : {target_std[3]:.6f}"
    )

    # ========================================================
    # SPATIAL COLLAPSE CHECK
    # ========================================================

    prediction_x_std = (
        prediction_std[0]
    )

    prediction_y_std = (
        prediction_std[1]
    )

    target_x_std = (
        target_std[0]
    )

    target_y_std = (
        target_std[1]
    )

    collapse_x = (
        prediction_x_std
        <
        0.01
    )

    collapse_y = (
        prediction_y_std
        <
        0.01
    )

    print()

    print("=" * 70)
    print(
        "SPATIAL COLLAPSE ANALYSIS"
    )
    print("=" * 70)

    print()

    print(
        f"Prediction X std : "
        f"{prediction_x_std:.6f}"
    )

    print(
        f"Target X std     : "
        f"{target_x_std:.6f}"
    )

    print(
        f"Prediction Y std : "
        f"{prediction_y_std:.6f}"
    )

    print(
        f"Target Y std     : "
        f"{target_y_std:.6f}"
    )

    print()

    if (
        collapse_x
        and
        collapse_y
    ):

        print(
            "WARNING:"
        )

        print(
            "Model prediction is spatially collapsed."
        )

        print(
            "X and Y prediction variation is extremely low."
        )

    elif collapse_x:

        print(
            "WARNING:"
        )

        print(
            "X localization appears collapsed."
        )

    elif collapse_y:

        print(
            "WARNING:"
        )

        print(
            "Y localization appears collapsed."
        )

    else:

        print(
            "Prediction spatial variation : OK"
        )

    # ========================================================
    # HEATMAP COLLAPSE ANALYSIS
    # ========================================================

    print()

    print("=" * 70)
    print(
        "HEATMAP SPATIAL ANALYSIS"
    )
    print("=" * 70)

    print()

    if mean_normalized_entropy > 0.90:

        print(
            "WARNING:"
        )

        print(
            "Heatmap is close to spatially uniform."
        )

        print(
            "The matcher is not concentrating "
            "probability on a location."
        )

    elif mean_normalized_entropy > 0.75:

        print(
            "WARNING:"
        )

        print(
            "Heatmap has weak spatial concentration."
        )

    else:

        print(
            "Heatmap spatial concentration : GOOD"
        )

    print()

    if mean_peak_probability < 0.02:

        print(
            "WARNING:"
        )

        print(
            "Peak probability is very low."
        )

    else:

        print(
            "Heatmap peak probability : ACCEPTABLE"
        )

    print()

    if peak_accuracy < 0.10:

        print(
            "WARNING:"
        )

        print(
            "Heatmap peak rarely matches "
            "the ground-truth cell."
        )

    elif peak_accuracy < 0.30:

        print(
            "Heatmap localization : WEAK"
        )

    else:

        print(
            "Heatmap localization : IMPROVING"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "project":
            "WaferMamba FinFET",

        "device":
            str(DEVICE),

        "test_samples":
            int(total_samples),

        "heatmap_size":
            [
                HEATMAP_SIZE,
                HEATMAP_SIZE
            ],

        "peak_accuracy":
            float(
                peak_accuracy
            ),

        "mean_peak_distance_cells":
            float(
                mean_peak_distance
            ),

        "mean_spatial_sum_error":
            float(
                mean_sum_error
            ),

        "mean_entropy":
            float(
                mean_entropy
            ),

        "mean_normalized_entropy":
            float(
                mean_normalized_entropy
            ),

        "mean_top3_concentration":
            float(
                mean_concentration
            ),

        "mean_peak_probability":
            float(
                mean_peak_probability
            ),

        "prediction_mean":
            prediction_mean.tolist(),

        "prediction_std":
            prediction_std.tolist(),

        "target_mean":
            target_mean.tolist(),

        "target_std":
            target_std.tolist(),

        "peak_coordinates":
            peak_coordinates,

        "target_heatmap_coordinates":
            target_coordinates,

        "heatmap_centroids":
            centroid_coordinates,

        "visualization_directory":
            str(
                VISUALIZATION_DIR
            )
    }

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ========================================================
    # FINAL
    # ========================================================

    print()

    print("=" * 70)

    print(
        "Heatmap results saved:"
    )

    print(
        RESULT_FILE
    )

    print()

    print(
        "Heatmap visualizations:"
    )

    print(
        VISUALIZATION_DIR
    )

    print()

    print("=" * 70)
    print(
        "WAFERMAMBA HEATMAP DIAGNOSIS COMPLETED"
    )
    print("=" * 70)

    print()


# ============================================================
# MAIN
# ============================================================

def main():

    print_header()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    test_loader = (
        create_test_loader()
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model, checkpoint_path = (
        load_model()
    )

    # --------------------------------------------------------
    # Diagnosis
    # --------------------------------------------------------

    diagnose(
        model,
        test_loader
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()