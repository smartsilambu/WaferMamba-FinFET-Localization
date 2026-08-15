import os
import sys
import json
import math
import importlib
import inspect
import numpy as np
import torch
from torch.utils.data import DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "test"
)

DATASET_FILE = os.path.join(
    PROJECT_ROOT,
    "dataset.py"
)

CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "best",
    "best_model.pth"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "test"
)

RESULT_FILE = os.path.join(
    RESULT_DIR,
    "test_results.json"
)

BATCH_SIZE = 16
NUM_WORKERS = 0
IMAGE_SIZE = 224


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    DEVICE = torch.device("cuda")

    print("GPU detected : YES")
    print(
        "GPU          :",
        torch.cuda.get_device_name(0)
    )

else:

    DEVICE = torch.device("cpu")

    print("GPU detected : NO")
    print("Fallback     : CPU")


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("WAFERMAMBA FINFET TESTING")
print("=" * 70)

print()
print("Project root :", PROJECT_ROOT)
print("Device       :", DEVICE)
print("Test dir     :", DATASET_DIR)
print("Checkpoint   :", CHECKPOINT)
print("Batch size   :", BATCH_SIZE)


# ============================================================
# CREATE RESULT DIRECTORY
# ============================================================

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD MODULE FROM FILE
# ============================================================

def load_module_from_file(
    file_path,
    module_name
):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    if spec is None or spec.loader is None:

        raise ImportError(
            f"Unable to load module:\n{file_path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# DATASET CLASS DETECTION
# ============================================================

def find_dataset_class(module):

    preferred_names = [
        "FinFETDataset",
        "FINFETDataset",
        "FinfetDataset"
    ]

    for name in preferred_names:

        if hasattr(module, name):

            cls = getattr(
                module,
                name
            )

            if inspect.isclass(cls):

                return cls

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    for name, obj in vars(module).items():

        if (
            inspect.isclass(obj)
            and "dataset" in name.lower()
        ):

            return obj

    raise ImportError(
        "FinFETDataset class was not found in dataset.py"
    )


# ============================================================
# DATASET CREATION
# ============================================================

def create_dataset(
    dataset_class,
    split
):

    print()
    print("=" * 60)
    print("CREATING TEST DATASET")
    print("=" * 60)

    signature = inspect.signature(
        dataset_class.__init__
    )

    params = signature.parameters

    print()
    print("Dataset constructor parameters:")

    for name, param in params.items():

        if name != "self":

            print(
                "  ",
                name,
                ":",
                param.default
            )

    # --------------------------------------------------------
    # Try split keyword
    # --------------------------------------------------------

    if "split" in params:

        split_param = params["split"]

        print()
        print(
            "Creating dataset with split =",
            split
        )

        try:

            dataset = dataset_class(
                split=split
            )

            return dataset

        except Exception as e:

            print(
                "split keyword failed:",
                str(e)
            )

    # --------------------------------------------------------
    # Try root + split
    # --------------------------------------------------------

    if (
        "root" in params
        and "split" in params
    ):

        try:

            dataset = dataset_class(
                DATASET_DIR,
                split=split
            )

            return dataset

        except Exception:
            pass

    # --------------------------------------------------------
    # Try data_dir + split
    # --------------------------------------------------------

    if (
        "data_dir" in params
        and "split" in params
    ):

        try:

            dataset = dataset_class(
                DATASET_DIR,
                split=split
            )

            return dataset

        except Exception:
            pass

    # --------------------------------------------------------
    # Try directory positional
    # --------------------------------------------------------

    try:

        dataset = dataset_class(
            DATASET_DIR
        )

        return dataset

    except Exception as e:

        raise RuntimeError(
            "Unable to create FinFETDataset.\n"
            f"Last error: {e}"
        )


# ============================================================
# SAMPLE EXTRACTION
# ============================================================

def extract_image_tensors(
    batch
):

    """
    Supports common dataset output formats:

    1.
    {
        reference_image: tensor,
        search_image: tensor,
        target: tensor
    }

    2.
    {
        reference: tensor,
        search: tensor,
        labels: tensor
    }

    3.
    tuple/list:
        (reference, search, target)

    4.
        (reference, search, target, ...)
    """

    reference = None
    search = None
    target = None

    # --------------------------------------------------------
    # Dictionary
    # --------------------------------------------------------

    if isinstance(batch, dict):

        reference_keys = [
            "reference_image",
            "reference",
            "ref",
            "reference_tensor"
        ]

        search_keys = [
            "search_image",
            "search",
            "query",
            "search_tensor"
        ]

        target_keys = [
            "target",
            "targets",
            "label",
            "labels",
            "bbox",
            "box",
            "ground_truth",
            "groundtruth"
        ]

        for key in reference_keys:

            if key in batch:

                reference = batch[key]
                break

        for key in search_keys:

            if key in batch:

                search = batch[key]
                break

        for key in target_keys:

            if key in batch:

                target = batch[key]
                break

    # --------------------------------------------------------
    # Tuple / List
    # --------------------------------------------------------

    elif isinstance(batch, (tuple, list)):

        if len(batch) >= 3:

            reference = batch[0]
            search = batch[1]
            target = batch[2]

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if reference is None:

        raise RuntimeError(
            "Unable to identify reference image "
            "from dataset batch."
        )

    if search is None:

        raise RuntimeError(
            "Unable to identify search image "
            "from dataset batch."
        )

    if target is None:

        raise RuntimeError(
            "Unable to identify target [X,Y,W,H] "
            "from dataset batch."
        )

    return (
        reference,
        search,
        target
    )


# ============================================================
# MODEL CLASS DETECTION
# ============================================================

def find_model_class(
    module
):

    preferred_names = [
        "WaferMambaFullPipeline",
        "WaferMambaFINFET",
        "WaferMambaFinFET",
        "WaferMambaModel"
    ]

    for name in preferred_names:

        if hasattr(module, name):

            cls = getattr(
                module,
                name
            )

            if inspect.isclass(cls):

                return cls

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    for name, obj in vars(module).items():

        if not inspect.isclass(obj):
            continue

        name_lower = name.lower()

        if (
            "wafermamba" in name_lower
            and "pipeline" in name_lower
        ):

            return obj

    raise ImportError(
        "WaferMamba model class not found "
        "inside models.pipeline_integration"
    )


# ============================================================
# MODEL CREATION
# ============================================================

def create_model():

    print()
    print("=" * 70)
    print("LOADING WAFERMAMBA MODEL")
    print("=" * 70)

    module = importlib.import_module(
        "models.pipeline_integration"
    )

    model_class = find_model_class(
        module
    )

    print(
        "Detected model class :",
        model_class.__name__
    )

    model = model_class()

    model = model.to(
        DEVICE
    )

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

    return model


# ============================================================
# LOAD CHECKPOINT
# ============================================================

def load_checkpoint(
    model
):

    print()
    print("=" * 70)
    print("LOADING BEST CHECKPOINT")
    print("=" * 70)

    if not os.path.exists(
        CHECKPOINT
    ):

        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT}"
        )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # State dict detection
    # --------------------------------------------------------

    if isinstance(
        checkpoint,
        dict
    ):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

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
                    "val_loss",
                    "N/A"
                )
            )

            print(
                "Training loss     :",
                checkpoint.get(
                    "train_loss",
                    "N/A"
                )
            )

        elif "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        else:

            # Might itself be a state dict
            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # --------------------------------------------------------
    # Remove DataParallel prefix
    # --------------------------------------------------------

    clean_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[
                len("module.") :
            ]

        clean_state_dict[key] = value

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    result = model.load_state_dict(
        clean_state_dict,
        strict=False
    )

    print()
    print(
        "Missing keys    :",
        len(result.missing_keys)
    )

    print(
        "Unexpected keys :",
        len(result.unexpected_keys)
    )

    if result.missing_keys:

        print()
        print(
            "WARNING: Missing model keys"
        )

        for key in result.missing_keys[:20]:

            print(
                "  ",
                key
            )

    if result.unexpected_keys:

        print()
        print(
            "WARNING: Unexpected checkpoint keys"
        )

        for key in result.unexpected_keys[:20]:

            print(
                "  ",
                key
            )

    print()
    print(
        "Model loaded successfully."
    )

    return model


# ============================================================
# MODEL FORWARD
# ============================================================

def model_forward(
    model,
    reference,
    search
):

    # --------------------------------------------------------
    # Standard WaferMamba pipeline
    # --------------------------------------------------------

    output = model(
        reference,
        search
    )

    # --------------------------------------------------------
    # Tensor output
    # --------------------------------------------------------

    if torch.is_tensor(output):

        prediction = output

        return prediction

    # --------------------------------------------------------
    # Dictionary output
    # --------------------------------------------------------

    if isinstance(
        output,
        dict
    ):

        prediction_keys = [
            "prediction",
            "predictions",
            "bbox",
            "box",
            "boxes",
            "localization",
            "output"
        ]

        for key in prediction_keys:

            if key in output:

                value = output[key]

                if torch.is_tensor(value):

                    return value

    # --------------------------------------------------------
    # Tuple / list output
    # --------------------------------------------------------

    if isinstance(
        output,
        (tuple, list)
    ):

        # Search all outputs for [N,4]
        for value in output:

            if not torch.is_tensor(value):
                continue

            if value.ndim == 2 and value.shape[-1] == 4:

                return value

        # Recursive search
        for value in output:

            if isinstance(
                value,
                dict
            ):

                for key in [
                    "prediction",
                    "predictions",
                    "bbox",
                    "box",
                    "output"
                ]:

                    if key in value:

                        candidate = value[key]

                        if torch.is_tensor(
                            candidate
                        ):

                            return candidate

    raise RuntimeError(
        "Unable to extract [X,Y,W,H] "
        "prediction from model output."
    )


# ============================================================
# NORMALIZE PREDICTION
# ============================================================

def normalize_prediction(
    prediction
):

    prediction = prediction.float()

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    if prediction.ndim == 1:

        prediction = prediction.unsqueeze(0)

    if (
        prediction.ndim != 2
        or prediction.shape[1] != 4
    ):

        raise RuntimeError(
            "Prediction must have shape [N,4].\n"
            f"Received: {tuple(prediction.shape)}"
        )

    # --------------------------------------------------------
    # Handle possible logits
    # --------------------------------------------------------

    # If values are outside 0..1, sigmoid them.
    if (
        prediction.min().item() < 0.0
        or prediction.max().item() > 1.0
    ):

        prediction = torch.sigmoid(
            prediction
        )

    prediction = torch.clamp(
        prediction,
        0.0,
        1.0
    )

    return prediction


# ============================================================
# IOU
# ============================================================

def compute_iou(
    pred,
    target
):

    px, py, pw, ph = pred
    tx, ty, tw, th = target

    px2 = px + pw
    py2 = py + ph

    tx2 = tx + tw
    ty2 = ty + th

    ix1 = max(
        px,
        tx
    )

    iy1 = max(
        py,
        ty
    )

    ix2 = min(
        px2,
        tx2
    )

    iy2 = min(
        py2,
        ty2
    )

    iw = max(
        0.0,
        ix2 - ix1
    )

    ih = max(
        0.0,
        iy2 - iy1
    )

    intersection = iw * ih

    pred_area = max(
        0.0,
        pw
    ) * max(
        0.0,
        ph
    )

    target_area = max(
        0.0,
        tw
    ) * max(
        0.0,
        th
    )

    union = (
        pred_area
        + target_area
        - intersection
    )

    if union <= 0:

        return 0.0

    return intersection / union


# ============================================================
# TEST
# ============================================================

def main():

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    print()
    print(
        "Dataset file :",
        DATASET_FILE
    )

    dataset_module = load_module_from_file(
        DATASET_FILE,
        "wafermamba_dataset"
    )

    print(
        "Dataset module loaded successfully."
    )

    dataset_class = find_dataset_class(
        dataset_module
    )

    print(
        "Detected dataset class :",
        dataset_class.__name__
    )

    # --------------------------------------------------------
    # Create test dataset
    # --------------------------------------------------------

    test_dataset = create_dataset(
        dataset_class,
        "test"
    )

    print()
    print(
        "Test samples :",
        len(test_dataset)
    )

    if len(test_dataset) == 0:

        raise RuntimeError(
            "Test dataset is empty."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            DEVICE.type == "cuda"
        )
    )

    print(
        "Test batches :",
        len(test_loader)
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    model = load_checkpoint(
        model
    )

    model.eval()

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    all_predictions = []
    all_targets = []

    # --------------------------------------------------------
    # Testing
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINFET TESTING STARTED")
    print("=" * 70)

    with torch.no_grad():

        for batch_index, batch in enumerate(
            test_loader,
            start=1
        ):

            reference, search, target = (
                extract_image_tensors(
                    batch
                )
            )

            reference = reference.to(
                DEVICE,
                non_blocking=True
            )

            search = search.to(
                DEVICE,
                non_blocking=True
            )

            target = target.to(
                DEVICE,
                non_blocking=True
            )

            # ------------------------------------------------
            # Target shape
            # ------------------------------------------------

            if target.ndim == 1:

                target = target.unsqueeze(0)

            if (
                target.ndim != 2
                or target.shape[1] != 4
            ):

                raise RuntimeError(
                    "Target must have shape [N,4].\n"
                    f"Received: {tuple(target.shape)}"
                )

            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            prediction = model_forward(
                model,
                reference,
                search
            )

            prediction = normalize_prediction(
                prediction
            )

            target = target.float()

            target = torch.clamp(
                target,
                0.0,
                1.0
            )

            # ------------------------------------------------
            # Safety
            # ------------------------------------------------

            if (
                prediction.shape[0]
                != target.shape[0]
            ):

                raise RuntimeError(
                    "Prediction/target batch size mismatch.\n"
                    f"Prediction : {prediction.shape}\n"
                    f"Target     : {target.shape}"
                )

            all_predictions.extend(
                prediction.cpu().numpy().tolist()
            )

            all_targets.extend(
                target.cpu().numpy().tolist()
            )

            if (
                batch_index == 1
                or batch_index % 10 == 0
                or batch_index == len(test_loader)
            ):

                print(
                    f"Batch {batch_index:3d}/"
                    f"{len(test_loader):3d} completed"
                )

    # --------------------------------------------------------
    # Convert
    # --------------------------------------------------------

    predictions = np.asarray(
        all_predictions,
        dtype=np.float32
    )

    targets = np.asarray(
        all_targets,
        dtype=np.float32
    )

    print()
    print(
        "Collected predictions :",
        predictions.shape
    )

    print(
        "Collected targets     :",
        targets.shape
    )

    # --------------------------------------------------------
    # Ensure exact sample count
    # --------------------------------------------------------

    if predictions.shape != targets.shape:

        raise RuntimeError(
            "Prediction and target shapes do not match."
        )

    if predictions.ndim != 2 or predictions.shape[1] != 4:

        raise RuntimeError(
            "Final prediction array is not [N,4]."
        )

    # --------------------------------------------------------
    # MAE
    # --------------------------------------------------------

    absolute_error = np.abs(
        predictions - targets
    )

    mae = np.mean(
        absolute_error,
        axis=0
    )

    mae_pixels = mae * IMAGE_SIZE

    # --------------------------------------------------------
    # IoU
    # --------------------------------------------------------

    ious = np.asarray(
        [
            compute_iou(
                predictions[i],
                targets[i]
            )
            for i in range(
                len(predictions)
            )
        ],
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Center error
    # --------------------------------------------------------

    center_error = np.sqrt(
        (
            predictions[:, 0]
            - targets[:, 0]
        ) ** 2
        +
        (
            predictions[:, 1]
            - targets[:, 1]
        ) ** 2
    )

    center_error_pixels = (
        center_error * IMAGE_SIZE
    )

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    def safe_corr(a, b):

        if (
            np.std(a) < 1e-12
            or np.std(b) < 1e-12
        ):

            return 0.0

        return float(
            np.corrcoef(
                a,
                b
            )[0, 1]
        )

    corr_x = safe_corr(
        predictions[:, 0],
        targets[:, 0]
    )

    corr_y = safe_corr(
        predictions[:, 1],
        targets[:, 1]
    )

    # --------------------------------------------------------
    # Variance ratio
    # --------------------------------------------------------

    target_x_std = float(
        np.std(targets[:, 0])
    )

    target_y_std = float(
        np.std(targets[:, 1])
    )

    pred_x_std = float(
        np.std(predictions[:, 0])
    )

    pred_y_std = float(
        np.std(predictions[:, 1])
    )

    variance_ratio_x = (
        pred_x_std / target_x_std
        if target_x_std > 0
        else 0.0
    )

    variance_ratio_y = (
        pred_y_std / target_y_std
        if target_y_std > 0
        else 0.0
    )

    spatial_collapse = (
        variance_ratio_x < 0.10
        or variance_ratio_y < 0.10
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    prediction_mean = np.mean(
        predictions,
        axis=0
    )

    prediction_std = np.std(
        predictions,
        axis=0
    )

    target_mean = np.mean(
        targets,
        axis=0
    )

    target_std = np.std(
        targets,
        axis=0
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("WAFERMAMBA FINFET TEST RESULTS")
    print("=" * 70)

    print()
    print(
        "Test samples :",
        len(predictions)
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
    print("IoU")

    print(
        f"Mean IoU     : {np.mean(ious):.6f}"
    )

    print(
        f"Median IoU   : {np.median(ious):.6f}"
    )

    print(
        f"IoU >= 0.10  : "
        f"{np.mean(ious >= 0.10) * 100:.2f}%"
    )

    print(
        f"IoU >= 0.25  : "
        f"{np.mean(ious >= 0.25) * 100:.2f}%"
    )

    print(
        f"IoU >= 0.50  : "
        f"{np.mean(ious >= 0.50) * 100:.2f}%"
    )

    print(
        f"IoU >= 0.75  : "
        f"{np.mean(ious >= 0.75) * 100:.2f}%"
    )

    print()
    print("Center Error")

    print(
        f"Normalized : "
        f"{np.mean(center_error):.6f}"
    )

    print(
        f"Pixels     : "
        f"{np.mean(center_error_pixels):.3f} px"
    )

    print()
    print("Position Correlation")

    print(
        f"X : {corr_x:.6f}"
    )

    print(
        f"Y : {corr_y:.6f}"
    )

    print()
    print("Prediction Statistics")

    print(
        f"X      mean={prediction_mean[0]:.6f} "
        f"std={prediction_std[0]:.6f}"
    )

    print(
        f"Y      mean={prediction_mean[1]:.6f} "
        f"std={prediction_std[1]:.6f}"
    )

    print(
        f"Width  mean={prediction_mean[2]:.6f} "
        f"std={prediction_std[2]:.6f}"
    )

    print(
        f"Height mean={prediction_mean[3]:.6f} "
        f"std={prediction_std[3]:.6f}"
    )

    print()
    print("Target Statistics")

    print(
        f"X      mean={target_mean[0]:.6f} "
        f"std={target_std[0]:.6f}"
    )

    print(
        f"Y      mean={target_mean[1]:.6f} "
        f"std={target_std[1]:.6f}"
    )

    print(
        f"Width  mean={target_mean[2]:.6f} "
        f"std={target_std[2]:.6f}"
    )

    print(
        f"Height mean={target_mean[3]:.6f} "
        f"std={target_std[3]:.6f}"
    )

    # --------------------------------------------------------
    # Spatial collapse
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SPATIAL COLLAPSE CHECK")
    print("=" * 70)

    print(
        f"Prediction X std : {pred_x_std:.6f}"
    )

    print(
        f"Target X std     : {target_x_std:.6f}"
    )

    print(
        f"X variance ratio : {variance_ratio_x:.6f}"
    )

    print()

    print(
        f"Prediction Y std : {pred_y_std:.6f}"
    )

    print(
        f"Target Y std     : {target_y_std:.6f}"
    )

    print(
        f"Y variance ratio : {variance_ratio_y:.6f}"
    )

    if spatial_collapse:

        print()
        print(
            "WARNING:"
        )

        print(
            "Spatial localization collapse detected."
        )

    else:

        print()
        print(
            "Spatial localization collapse : NOT DETECTED"
        )

    # --------------------------------------------------------
    # First 10
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FIRST 10 PREDICTIONS VS TARGETS")
    print("=" * 70)

    print(
        "ID | Pred X  Pred Y  Pred W  Pred H | "
        "GT X    GT Y    GT W    GT H"
    )

    print(
        "-" * 75
    )

    display_count = min(
        10,
        len(predictions)
    )

    for i in range(
        display_count
    ):

        p = predictions[i]
        t = targets[i]

        print(
            f"{i:2d} | "
            f"{p[0]:.4f}  "
            f"{p[1]:.4f}  "
            f"{p[2]:.4f}  "
            f"{p[3]:.4f} | "
            f"{t[0]:.4f}  "
            f"{t[1]:.4f}  "
            f"{t[2]:.4f}  "
            f"{t[3]:.4f}"
        )

    # ========================================================
    # SAVE COMPLETE JSON
    # ========================================================

    print()
    print("=" * 70)
    print("SAVING COMPLETE TEST RESULTS")
    print("=" * 70)

    # --------------------------------------------------------
    # IMPORTANT:
    # Save ALL 750 predictions and targets.
    # --------------------------------------------------------

    result_data = {

        "project": "WaferMamba-FinFET",

        "device": str(
            DEVICE
        ),

        "samples": int(
            len(predictions)
        ),

        "checkpoint": CHECKPOINT,

        "image_size": IMAGE_SIZE,

        "predictions": [
            [
                float(x)
                for x in row
            ]
            for row in predictions
        ],

        "targets": [
            [
                float(x)
                for x in row
            ]
            for row in targets
        ],

        "ious": [
            float(x)
            for x in ious
        ],

        "center_errors": [
            float(x)
            for x in center_error
        ],

        "metrics": {

            "mae_normalized": {

                "x": float(mae[0]),
                "y": float(mae[1]),
                "width": float(mae[2]),
                "height": float(mae[3])
            },

            "mae_pixels": {

                "x": float(mae_pixels[0]),
                "y": float(mae_pixels[1]),
                "width": float(mae_pixels[2]),
                "height": float(mae_pixels[3])
            },

            "mean_iou": float(
                np.mean(ious)
            ),

            "median_iou": float(
                np.median(ious)
            ),

            "iou_accuracy": {

                "0.10": float(
                    np.mean(
                        ious >= 0.10
                    )
                ),

                "0.25": float(
                    np.mean(
                        ious >= 0.25
                    )
                ),

                "0.50": float(
                    np.mean(
                        ious >= 0.50
                    )
                ),

                "0.75": float(
                    np.mean(
                        ious >= 0.75
                    )
                )
            },

            "center_error_normalized": float(
                np.mean(center_error)
            ),

            "center_error_pixels": float(
                np.mean(center_error_pixels)
            ),

            "correlation": {

                "x": corr_x,
                "y": corr_y
            },

            "prediction_mean": [
                float(x)
                for x in prediction_mean
            ],

            "prediction_std": [
                float(x)
                for x in prediction_std
            ],

            "target_mean": [
                float(x)
                for x in target_mean
            ],

            "target_std": [
                float(x)
                for x in target_std
            ],

            "variance_ratio": {

                "x": float(
                    variance_ratio_x
                ),

                "y": float(
                    variance_ratio_y
                )
            },

            "spatial_collapse": bool(
                spatial_collapse
            )
        }
    }

    # --------------------------------------------------------
    # Write JSON
    # --------------------------------------------------------

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result_data,
            f,
            indent=4
        )

    print()
    print(
        "Results saved:"
    )

    print(
        RESULT_FILE
    )

    # --------------------------------------------------------
    # Verify JSON
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("RESULT FILE VERIFICATION")
    print("=" * 70)

    with open(
        RESULT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        verify_data = json.load(
            f
        )

    saved_predictions = np.asarray(
        verify_data["predictions"]
    )

    saved_targets = np.asarray(
        verify_data["targets"]
    )

    print(
        "Saved predictions shape :",
        saved_predictions.shape
    )

    print(
        "Saved targets shape     :",
        saved_targets.shape
    )

    if (
        saved_predictions.shape
        == predictions.shape
        and
        saved_targets.shape
        == targets.shape
    ):

        print()
        print(
            "Prediction storage : PASS"
        )

        print(
            "Target storage     : PASS"
        )

    else:

        raise RuntimeError(
            "JSON verification failed."
        )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 70)
    print("WAFERMAMBA FINFET TEST COMPLETED")
    print("=" * 70)

    print()
    print(
        "750 individual predictions "
        "and targets are now saved."
    )

    print()
    print(
        "Next command:"
    )

    print(
        "py visualize_predictions.py"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as e:

        print()
        print("=" * 70)
        print("STATUS : FAILED")
        print("=" * 70)

        print(
            "Error type :",
            type(e).__name__
        )

        print(
            "Error      :",
            str(e)
        )

        print("=" * 70)

        raise