import os
import sys
import json
import importlib.util
import inspect
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

TRAIN_DIR = PROJECT_ROOT / "data" / "train"
VAL_DIR = PROJECT_ROOT / "data" / "validation"

DATASET_FILE = PROJECT_ROOT / "dataset.py"
MODEL_FILE = PROJECT_ROOT / "models" / "pipeline_integration.py"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "best"
CHECKPOINT_FILE = CHECKPOINT_DIR / "best_model.pth"

IMAGE_SIZE = 224

# Fast but useful training
EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# PRINT HEADER
# ============================================================

print("GPU detected :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Device       : CUDA")
else:
    print("Fallback     : CPU")

print()
print("=" * 70)
print("WAFERMAMBA FINFET BEST TRAINING")
print("=" * 70)

print()
print("Project root :", PROJECT_ROOT)
print("Device       :", DEVICE)
print("Epochs       :", EPOCHS)
print("Batch size   :", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Image size   :", IMAGE_SIZE)
print("Workers      :", NUM_WORKERS)


# ============================================================
# MODULE LOADER
# ============================================================

def load_module(file_path, module_name):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path)
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# DATASET CLASS FINDER
# ============================================================

def find_dataset_class(module):

    if hasattr(module, "FinFETDataset"):
        return module.FinFETDataset

    for name, obj in inspect.getmembers(module, inspect.isclass):

        if name.lower() == "finfetdataset":
            return obj

    raise RuntimeError(
        "FinFETDataset class was not found in dataset.py"
    )


# ============================================================
# DATASET CREATION
# ============================================================

def create_dataset(dataset_class, split_dir):

    print()
    print("-" * 70)
    print("Creating dataset :", split_dir.name)
    print("-" * 70)

    # --------------------------------------------------------
    # IMPORTANT:
    # Always force image_size to integer 224.
    # --------------------------------------------------------

    possible_kwargs = {
        "split": str(split_dir),
        "image_size": IMAGE_SIZE
    }

    signature = inspect.signature(dataset_class)

    valid_parameters = signature.parameters

    kwargs = {}

    for key, value in possible_kwargs.items():

        if key in valid_parameters:
            kwargs[key] = value

    # --------------------------------------------------------
    # Some versions of dataset.py may use root/data_dir.
    # --------------------------------------------------------

    if "root" in valid_parameters and "split" not in valid_parameters:
        kwargs["root"] = str(split_dir)

    elif "data_dir" in valid_parameters and "split" not in valid_parameters:
        kwargs["data_dir"] = str(split_dir)

    elif "directory" in valid_parameters and "split" not in valid_parameters:
        kwargs["directory"] = str(split_dir)

    print("Dataset arguments:")

    for k, v in kwargs.items():
        print(" ", k, ":", v)

    dataset = dataset_class(**kwargs)

    print()
    print("Dataset created successfully.")
    print("Samples :", len(dataset))

    return dataset


# ============================================================
# BATCH EXTRACTION
# ============================================================

def extract_batch(batch):

    """
    Supports common FinFETDataset return formats.

    Expected eventually:
        reference_image
        search_image
        target
    """

    reference = None
    search = None
    target = None

    if isinstance(batch, dict):

        keys = list(batch.keys())

        # reference
        for key in [
            "reference",
            "reference_image",
            "ref",
            "ref_image"
        ]:
            if key in batch:
                reference = batch[key]
                break

        # search
        for key in [
            "search",
            "search_image",
            "query",
            "query_image"
        ]:
            if key in batch:
                search = batch[key]
                break

        # target
        for key in [
            "target",
            "targets",
            "bbox",
            "box",
            "label",
            "labels"
        ]:
            if key in batch:
                target = batch[key]
                break

        # Individual coordinate labels
        if target is None:

            coordinate_names = [
                "x",
                "y",
                "width",
                "height"
            ]

            if all(k in batch for k in coordinate_names):

                target = torch.stack(
                    [
                        batch["x"],
                        batch["y"],
                        batch["width"],
                        batch["height"]
                    ],
                    dim=-1
                )

    elif isinstance(batch, (list, tuple)):

        if len(batch) >= 3:

            reference = batch[0]
            search = batch[1]
            target = batch[2]

    else:

        raise RuntimeError(
            "Unsupported dataset output type: "
            + str(type(batch))
        )

    if reference is None:
        raise RuntimeError(
            "Unable to find reference image in dataset batch."
        )

    if search is None:
        raise RuntimeError(
            "Unable to find search image in dataset batch."
        )

    if target is None:
        raise RuntimeError(
            "Unable to find target [X,Y,W,H] in dataset batch."
        )

    return reference, search, target


# ============================================================
# TARGET NORMALIZATION
# ============================================================

def prepare_target(target):

    if not torch.is_tensor(target):
        target = torch.tensor(
            target,
            dtype=torch.float32
        )

    target = target.float()

    if target.ndim == 1:
        target = target.unsqueeze(0)

    # [B,4]
    if target.shape[-1] != 4:

        if target.numel() % 4 != 0:
            raise RuntimeError(
                f"Invalid target shape: {tuple(target.shape)}"
            )

        target = target.reshape(-1, 4)

    target = torch.nan_to_num(
        target,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    target = target.clamp(0.0, 1.0)

    return target


# ============================================================
# MODEL CREATION
# ============================================================

def create_model(model_module):

    model_class = None

    if hasattr(
        model_module,
        "WaferMambaFullPipeline"
    ):
        model_class = model_module.WaferMambaFullPipeline

    if model_class is None:

        for name, obj in inspect.getmembers(
            model_module,
            inspect.isclass
        ):

            if name == "WaferMambaFullPipeline":
                model_class = obj
                break

    if model_class is None:
        raise RuntimeError(
            "WaferMambaFullPipeline not found."
        )

    print()
    print("Detected model class :", model_class.__name__)

    model = model_class()

    model = model.to(DEVICE)

    return model


# ============================================================
# MODEL FORWARD
# ============================================================

def model_forward(model, reference, search):

    # First try normal positional call
    try:

        output = model(
            reference,
            search
        )

        return output

    except TypeError:
        pass

    # Try keyword format
    try:

        output = model(
            reference=reference,
            search=search
        )

        return output

    except TypeError:
        pass

    # Try common alternative names
    try:

        output = model(
            reference_image=reference,
            search_image=search
        )

        return output

    except Exception as exc:

        raise RuntimeError(
            "Unable to execute WaferMamba forward().\n"
            f"Original error: {exc}"
        )


# ============================================================
# OUTPUT EXTRACTION
# ============================================================

def extract_prediction(output):

    prediction = None

    if torch.is_tensor(output):

        prediction = output

    elif isinstance(output, dict):

        for key in [
            "prediction",
            "predictions",
            "bbox",
            "box",
            "output",
            "outputs"
        ]:

            if key in output:

                value = output[key]

                if torch.is_tensor(value):
                    prediction = value
                    break

    elif isinstance(output, (list, tuple)):

        for item in output:

            if torch.is_tensor(item):

                if item.ndim >= 2 and item.shape[-1] == 4:

                    prediction = item
                    break

    if prediction is None:

        raise RuntimeError(
            "Unable to obtain [X,Y,W,H] prediction "
            "from WaferMamba model output."
        )

    if prediction.ndim == 1:
        prediction = prediction.unsqueeze(0)

    if prediction.shape[-1] != 4:

        raise RuntimeError(
            "Prediction must have shape [B,4]. "
            f"Got {tuple(prediction.shape)}"
        )

    return prediction


# ============================================================
# LOSS
# ============================================================

class LocalizationLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.smooth_l1 = nn.SmoothL1Loss()

        self.mse = nn.MSELoss()

    def forward(self, prediction, target):

        # Stronger position learning
        pos_loss = self.smooth_l1(
            prediction[:, :2],
            target[:, :2]
        )

        # Width / height learning
        size_loss = self.smooth_l1(
            prediction[:, 2:],
            target[:, 2:]
        )

        # Overall regression
        total_loss = (
            2.0 * pos_loss
            +
            1.0 * size_loss
        )

        return total_loss


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    count = 0

    for batch in loader:

        reference, search, target = extract_batch(batch)

        reference = reference.to(
            DEVICE,
            non_blocking=True
        ).float()

        search = search.to(
            DEVICE,
            non_blocking=True
        ).float()

        target = prepare_target(target).to(DEVICE)

        prediction_raw = model_forward(
            model,
            reference,
            search
        )

        prediction = extract_prediction(
            prediction_raw
        )

        prediction = prediction.float()

        # Keep prediction in valid range
        prediction = prediction.clamp(
            0.0,
            1.0
        )

        loss = criterion(
            prediction,
            target
        )

        batch_size = target.shape[0]

        total_loss += loss.item() * batch_size

        count += batch_size

    if count == 0:
        return float("inf")

    return total_loss / count


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    epoch
):

    model.train()

    total_loss = 0.0

    count = 0

    total_batches = len(loader)

    for batch_index, batch in enumerate(loader, 1):

        reference, search, target = extract_batch(batch)

        reference = reference.to(
            DEVICE,
            non_blocking=True
        ).float()

        search = search.to(
            DEVICE,
            non_blocking=True
        ).float()

        target = prepare_target(target).to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction_raw = model_forward(
            model,
            reference,
            search
        )

        prediction = extract_prediction(
            prediction_raw
        )

        prediction = prediction.float()

        # Prevent invalid regression values
        prediction = prediction.clamp(
            0.0,
            1.0
        )

        loss = criterion(
            prediction,
            target
        )

        if not torch.isfinite(loss):

            print(
                "\nWARNING: Non-finite loss detected."
            )

            continue

        loss.backward()

        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        batch_size = target.shape[0]

        total_loss += loss.item() * batch_size

        count += batch_size

        if (
            batch_index == 1
            or batch_index % 50 == 0
            or batch_index == total_batches
        ):

            current_loss = total_loss / max(
                count,
                1
            )

            print(
                f"Epoch {epoch:02d} | "
                f"Batch {batch_index:03d}/{total_batches:03d} | "
                f"Loss {current_loss:.6f}"
            )

    return total_loss / max(count, 1)


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss
):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "training_loss":
            float(train_loss),

        "validation_loss":
            float(val_loss),

        "image_size":
            IMAGE_SIZE,

        "project":
            "WaferMamba FinFET"
    }

    torch.save(
        checkpoint,
        CHECKPOINT_FILE
    )


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        # ----------------------------------------------------
        # LOAD DATASET
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("LOADING FINFET DATASET")
        print("=" * 70)

        dataset_module = load_module(
            DATASET_FILE,
            "wafermamba_dataset"
        )

        dataset_class = find_dataset_class(
            dataset_module
        )

        print(
            "Dataset class :",
            dataset_class.__name__
        )

        print(
            "Dataset file  :",
            DATASET_FILE
        )

        # ----------------------------------------------------
        # CREATE DATASETS
        # ----------------------------------------------------

        train_dataset = create_dataset(
            dataset_class,
            TRAIN_DIR
        )

        val_dataset = create_dataset(
            dataset_class,
            VAL_DIR
        )

        # ----------------------------------------------------
        # DATA LOADERS
        # ----------------------------------------------------

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            drop_last=False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            drop_last=False
        )

        print()
        print("=" * 70)
        print("DATASET SUMMARY")
        print("=" * 70)

        print(
            "Train samples :",
            len(train_dataset)
        )

        print(
            "Val samples   :",
            len(val_dataset)
        )

        print(
            "Train batches :",
            len(train_loader)
        )

        print(
            "Val batches   :",
            len(val_loader)
        )

        # ----------------------------------------------------
        # CHECK FIRST BATCH
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("CHECKING FIRST BATCH")
        print("=" * 70)

        first_batch = next(
            iter(train_loader)
        )

        reference, search, target = extract_batch(
            first_batch
        )

        print(
            "Reference :",
            tuple(reference.shape)
        )

        print(
            "Search    :",
            tuple(search.shape)
        )

        print(
            "Target    :",
            tuple(target.shape)
        )

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("LOADING WAFERMAMBA MODEL")
        print("=" * 70)

        model_module = load_module(
            MODEL_FILE,
            "wafermamba_pipeline"
        )

        model = create_model(
            model_module
        )

        total_parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        trainable_parameters = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(
            "Total parameters     :",
            total_parameters
        )

        print(
            "Trainable parameters :",
            trainable_parameters
        )

        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=1
        )

        criterion = LocalizationLoss()

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("TRAINING STARTED")
        print("=" * 70)

        best_val_loss = float("inf")

        history = []

        for epoch in range(
            1,
            EPOCHS + 1
        ):

            print()
            print(
                "=" * 70
            )

            print(
                f"EPOCH {epoch}/{EPOCHS}"
            )

            print(
                "=" * 70
            )

            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                epoch
            )

            val_loss = validate(
                model,
                val_loader,
                criterion
            )

            scheduler.step(
                val_loss
            )

            current_lr = optimizer.param_groups[0]["lr"]

            print()
            print(
                f"Epoch {epoch}/{EPOCHS}"
            )

            print(
                f"Train Loss : {train_loss:.6f}"
            )

            print(
                f"Val Loss   : {val_loss:.6f}"
            )

            print(
                f"LR         : {current_lr:.8f}"
            )

            history.append({

                "epoch": epoch,

                "train_loss":
                    float(train_loss),

                "validation_loss":
                    float(val_loss),

                "learning_rate":
                    float(current_lr)
            })

            # ------------------------------------------------
            # BEST MODEL
            # ------------------------------------------------

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save_checkpoint(
                    model,
                    optimizer,
                    epoch,
                    train_loss,
                    val_loss
                )

                print()
                print(
                    "BEST MODEL SAVED"
                )

                print(
                    CHECKPOINT_FILE
                )

        # ----------------------------------------------------
        # SAVE TRAINING HISTORY
        # ----------------------------------------------------

        results_dir = (
            PROJECT_ROOT
            / "results"
            / "training"
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        history_file = (
            results_dir
            / "training_history.json"
        )

        with open(
            history_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                history,
                f,
                indent=4
            )

        # ----------------------------------------------------
        # FINAL
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("WAFERMAMBA TRAINING COMPLETED")
        print("=" * 70)

        print()
        print(
            "Best validation loss :",
            best_val_loss
        )

        print()
        print(
            "Best checkpoint:"
        )

        print(
            CHECKPOINT_FILE
        )

        print()
        print(
            "Training history:"
        )

        print(
            history_file
        )

        print()
        print(
            "=" * 70
        )

        print(
            "NEXT COMMAND"
        )

        print(
            "py test_wafermamba.py"
        )

        print(
            "=" * 70
        )

    except Exception as exc:

        print()
        print("=" * 70)
        print("TRAINING FAILED")
        print("=" * 70)

        print()
        print(
            "Error:",
            type(exc).__name__
        )

        print(
            str(exc)
        )

        print()
        traceback.print_exc()

        print()
        print(
            "=" * 70
        )

        sys.exit(1)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()