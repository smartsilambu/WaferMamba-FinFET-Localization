import json
from pathlib import Path

import numpy as np
import torch

from dataset import create_dataloader
from models.wafermamba_model import WaferMambaFinFET


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "best"
    / "best_model.pth"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "test"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_FILE = (
    RESULTS_DIR
    / "test_results.json"
)

BATCH_SIZE = 16
NUM_WORKERS = 0

IMAGE_SIZE = 224

IOU_THRESHOLD = 0.50


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# IOU
# ============================================================

def calculate_iou(prediction, target):

    # --------------------------------------------------------
    # Prediction
    # [X, Y, Width, Height]
    # --------------------------------------------------------

    pred_x1 = prediction[:, 0]
    pred_y1 = prediction[:, 1]

    pred_x2 = (
        prediction[:, 0]
        + prediction[:, 2]
    )

    pred_y2 = (
        prediction[:, 1]
        + prediction[:, 3]
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    target_x1 = target[:, 0]
    target_y1 = target[:, 1]

    target_x2 = (
        target[:, 0]
        + target[:, 2]
    )

    target_y2 = (
        target[:, 1]
        + target[:, 3]
    )

    # --------------------------------------------------------
    # Intersection
    # --------------------------------------------------------

    inter_x1 = torch.maximum(
        pred_x1,
        target_x1
    )

    inter_y1 = torch.maximum(
        pred_y1,
        target_y1
    )

    inter_x2 = torch.minimum(
        pred_x2,
        target_x2
    )

    inter_y2 = torch.minimum(
        pred_y2,
        target_y2
    )

    inter_width = torch.clamp(
        inter_x2 - inter_x1,
        min=0.0
    )

    inter_height = torch.clamp(
        inter_y2 - inter_y1,
        min=0.0
    )

    intersection = (
        inter_width
        * inter_height
    )

    # --------------------------------------------------------
    # Areas
    # --------------------------------------------------------

    pred_area = (
        prediction[:, 2]
        * prediction[:, 3]
    )

    target_area = (
        target[:, 2]
        * target[:, 3]
    )

    # --------------------------------------------------------
    # Union
    # --------------------------------------------------------

    union = (
        pred_area
        + target_area
        - intersection
    )

    # --------------------------------------------------------
    # IoU
    # --------------------------------------------------------

    iou = (
        intersection
        / torch.clamp(
            union,
            min=1e-8
        )
    )

    return iou


# ============================================================
# CENTER ERROR
# ============================================================

def calculate_center_error(
    prediction,
    target
):

    # --------------------------------------------------------
    # Prediction center
    # --------------------------------------------------------

    pred_center_x = (
        prediction[:, 0]
        + prediction[:, 2] / 2.0
    )

    pred_center_y = (
        prediction[:, 1]
        + prediction[:, 3] / 2.0
    )

    # --------------------------------------------------------
    # Target center
    # --------------------------------------------------------

    target_center_x = (
        target[:, 0]
        + target[:, 2] / 2.0
    )

    target_center_y = (
        target[:, 1]
        + target[:, 3] / 2.0
    )

    # --------------------------------------------------------
    # Distance
    # --------------------------------------------------------

    dx = (
        pred_center_x
        - target_center_x
    )

    dy = (
        pred_center_y
        - target_center_y
    )

    error = torch.sqrt(
        dx ** 2
        + dy ** 2
    )

    return error


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("LOADING BEST WAFERMAMBA FINFET MODEL")
    print("=" * 70)

    print()

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            "\nCheckpoint not found:\n"
            f"{CHECKPOINT_PATH}\n\n"
            "Run train.py first."
        )

    print(
        "Checkpoint found:"
    )

    print(
        CHECKPOINT_PATH
    )

    # --------------------------------------------------------
    # IMPORTANT
    #
    # Current constructor is:
    #
    # WaferMambaFinFET(
    #     feature_channels=256,
    #     mamba_dim=128
    # )
    #
    # DO NOT use:
    # feature_dim
    # d_model
    # --------------------------------------------------------

    model = WaferMambaFinFET(
        feature_channels=256,
        mamba_dim=128
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Checkpoint format
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and
        "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

        model.load_state_dict(
            state_dict,
            strict=True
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

        # Raw state_dict checkpoint

        model.load_state_dict(
            checkpoint,
            strict=True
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

    print()

    print(
        "Checkpoint:"
    )

    print(
        CHECKPOINT_PATH
    )

    return model


# ============================================================
# TEST MODEL
# ============================================================

def test_model(
    model,
    test_loader
):

    print()
    print("=" * 70)
    print("FINFET TESTING")
    print("=" * 70)

    print()

    total_samples = 0

    # --------------------------------------------------------
    # MAE
    # --------------------------------------------------------

    total_mae = np.zeros(
        4,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    total_iou = 0.0

    total_center_error = 0.0

    correct_iou = 0

    # --------------------------------------------------------
    # Store predictions
    # --------------------------------------------------------

    predictions = []

    targets = []

    ious = []

    center_errors = []

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    with torch.no_grad():

        for batch_number, batch in enumerate(
            test_loader,
            start=1
        ):

            # ------------------------------------------------
            # Inputs
            # ------------------------------------------------

            reference = batch[
                "reference"
            ].to(
                DEVICE
            )

            search = batch[
                "search"
            ].to(
                DEVICE
            )

            target = batch[
                "target"
            ].to(
                DEVICE
            )

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            output = model(
                reference,
                search
            )

            # ------------------------------------------------
            # Model output validation
            # ------------------------------------------------

            if isinstance(
                output,
                dict
            ):

                if "prediction" not in output:

                    raise RuntimeError(
                        "Model output dictionary "
                        "does not contain 'prediction'."
                    )

                prediction = output[
                    "prediction"
                ]

            else:

                prediction = output

            # ------------------------------------------------
            # Prediction shape check
            # ------------------------------------------------

            if prediction.ndim != 2:

                raise RuntimeError(
                    "Invalid prediction shape: "
                    f"{prediction.shape}"
                )

            if prediction.shape[1] != 4:

                raise RuntimeError(
                    "Expected prediction shape "
                    "(B, 4), got "
                    f"{prediction.shape}"
                )

            # ------------------------------------------------
            # Clamp predictions
            #
            # X,Y,W,H are normalized.
            # ------------------------------------------------

            prediction = torch.clamp(
                prediction,
                0.0,
                1.0
            )

            # ------------------------------------------------
            # MAE
            # ------------------------------------------------

            absolute_error = torch.abs(
                prediction
                - target
            )

            batch_mae = (
                absolute_error.mean(
                    dim=0
                )
            )

            current_batch_size = (
                target.size(0)
            )

            total_mae += (
                batch_mae
                .cpu()
                .numpy()
                * current_batch_size
            )

            # ------------------------------------------------
            # IoU
            # ------------------------------------------------

            iou = calculate_iou(
                prediction,
                target
            )

            total_iou += (
                iou.sum().item()
            )

            # ------------------------------------------------
            # Center error
            # ------------------------------------------------

            center_error = calculate_center_error(
                prediction,
                target
            )

            total_center_error += (
                center_error.sum().item()
            )

            # ------------------------------------------------
            # IoU accuracy
            # ------------------------------------------------

            correct_iou += (
                (
                    iou
                    >= IOU_THRESHOLD
                )
                .sum()
                .item()
            )

            total_samples += (
                current_batch_size
            )

            # ------------------------------------------------
            # Save arrays
            # ------------------------------------------------

            predictions.extend(
                prediction
                .cpu()
                .numpy()
                .tolist()
            )

            targets.extend(
                target
                .cpu()
                .numpy()
                .tolist()
            )

            ious.extend(
                iou
                .cpu()
                .numpy()
                .tolist()
            )

            center_errors.extend(
                center_error
                .cpu()
                .numpy()
                .tolist()
            )

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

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
                    f" completed"
                )

    # ========================================================
    # FINAL METRICS
    # ========================================================

    if total_samples == 0:

        raise RuntimeError(
            "No test samples were processed."
        )

    mae = (
        total_mae
        / total_samples
    )

    mean_iou = (
        total_iou
        / total_samples
    )

    mean_center_error = (
        total_center_error
        / total_samples
    )

    localization_accuracy = (
        correct_iou
        / total_samples
    )

    # --------------------------------------------------------
    # Pixel conversion
    # --------------------------------------------------------

    mae_pixels = (
        mae
        * IMAGE_SIZE
    )

    center_error_pixels = (
        mean_center_error
        * IMAGE_SIZE
    )

    # ========================================================
    # PREDICTION STATISTICS
    # ========================================================

    prediction_array = np.asarray(
        predictions,
        dtype=np.float64
    )

    target_array = np.asarray(
        targets,
        dtype=np.float64
    )

    prediction_mean = (
        prediction_array.mean(
            axis=0
        )
    )

    prediction_std = (
        prediction_array.std(
            axis=0
        )
    )

    target_mean = (
        target_array.mean(
            axis=0
        )
    )

    target_std = (
        target_array.std(
            axis=0
        )
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("=" * 70)
    print("FINFET TEST RESULTS")
    print("=" * 70)

    print()

    print(
        "Test samples :",
        total_samples
    )

    print()

    print("MAE - Normalized")

    print(
        f"X      : {mae[0]:.6f}"
    )

    print(
        f"Y      : {mae[1]:.6f}"
    )

    print(
        f"Width  : {mae[2]:.6f}"
    )

    print(
        f"Height : {mae[3]:.6f}"
    )

    print()

    print("MAE - Pixels")

    print(
        f"X      : {mae_pixels[0]:.3f} px"
    )

    print(
        f"Y      : {mae_pixels[1]:.3f} px"
    )

    print(
        f"Width  : {mae_pixels[2]:.3f} px"
    )

    print(
        f"Height : {mae_pixels[3]:.3f} px"
    )

    print()

    print(
        f"Mean IoU : {mean_iou:.6f}"
    )

    print(
        f"Center Error : "
        f"{mean_center_error:.6f}"
    )

    print(
        f"Center Error : "
        f"{center_error_pixels:.3f} px"
    )

    print()

    print(
        "Localization Accuracy "
        f"(IoU >= {IOU_THRESHOLD:.2f}) : "
        f"{localization_accuracy * 100:.2f}%"
    )

    # ========================================================
    # PREDICTION STATISTICS
    # ========================================================

    print()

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

    print()

    print("=" * 70)
    print("SPATIAL COLLAPSE CHECK")
    print("=" * 70)

    collapse_x = (
        prediction_std[0] < 0.01
        and target_std[0] > 0.05
    )

    collapse_y = (
        prediction_std[1] < 0.01
        and target_std[1] > 0.05
    )

    print()

    print(
        f"Prediction X std : "
        f"{prediction_std[0]:.6f}"
    )

    print(
        f"Target X std     : "
        f"{target_std[0]:.6f}"
    )

    print(
        f"Prediction Y std : "
        f"{prediction_std[1]:.6f}"
    )

    print(
        f"Target Y std     : "
        f"{target_std[1]:.6f}"
    )

    print()

    if collapse_x or collapse_y:

        print(
            "WARNING:"
        )

        print(
            "Spatial localization collapse "
            "is still present."
        )

    else:

        print(
            "Spatial variation check : PASS"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results = {

        "dataset": "FinFET",

        "test_samples":
            int(total_samples),

        "device":
            str(DEVICE),

        "checkpoint":
            str(CHECKPOINT_PATH),

        "iou_threshold":
            float(IOU_THRESHOLD),

        "mae_normalized": {

            "x":
                float(mae[0]),

            "y":
                float(mae[1]),

            "width":
                float(mae[2]),

            "height":
                float(mae[3])
        },

        "mae_pixels": {

            "x":
                float(mae_pixels[0]),

            "y":
                float(mae_pixels[1]),

            "width":
                float(mae_pixels[2]),

            "height":
                float(mae_pixels[3])
        },

        "mean_iou":
            float(mean_iou),

        "mean_center_error_normalized":
            float(mean_center_error),

        "mean_center_error_pixels":
            float(center_error_pixels),

        "localization_accuracy":
            float(localization_accuracy),

        "prediction_mean":
            prediction_mean.tolist(),

        "prediction_std":
            prediction_std.tolist(),

        "target_mean":
            target_mean.tolist(),

        "target_std":
            target_std.tolist(),

        "spatial_collapse": {

            "x":
                bool(collapse_x),

            "y":
                bool(collapse_y)
        },

        "predictions":
            predictions,

        "targets":
            targets,

        "iou_per_sample":
            ious,

        "center_error_per_sample":
            center_errors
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

    print()

    print(
        "Results saved to:"
    )

    print(
        RESULT_FILE
    )

    print()

    print("=" * 70)
    print("FINFET TEST COMPLETED")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("WAFERMAMBA FINFET TEST")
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
        "Checkpoint   :",
        CHECKPOINT_PATH
    )

    # ========================================================
    # CREATE TEST DATALOADER
    # ========================================================

    print()
    print("=" * 70)
    print("CREATING TEST DATASET")
    print("=" * 70)

    test_loader = create_dataloader(
        split="test",
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print()

    test_samples = len(
        test_loader.dataset
    )

    print(
        "Test samples :",
        test_samples
    )

    if test_samples != 750:

        raise RuntimeError(
            "Expected 750 test samples, "
            f"but found {test_samples}"
        )

    print(
        "Test dataset : 750 OK"
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = load_model()

    # ========================================================
    # TEST
    # ========================================================

    test_model(
        model,
        test_loader
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    main()