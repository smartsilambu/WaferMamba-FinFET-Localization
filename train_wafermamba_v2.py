# train_wafermamba.py
# ================================================================
# WAFERMAMBA - FAST LOCALIZATION TRAINING
# ================================================================

import os
import sys
import json
import importlib.util
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ================================================================
# CONFIGURATION
# ================================================================

ROOT = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(ROOT, "data", "train")
VAL_DIR   = os.path.join(ROOT, "data", "validation")

CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
BEST_DIR = os.path.join(CHECKPOINT_DIR, "best")
LAST_DIR = os.path.join(CHECKPOINT_DIR, "last")

os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(LAST_DIR, exist_ok=True)

EPOCHS = 5
BATCH_SIZE = 8
LR = 1e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 0
IMAGE_SIZE = 224

SEED = 42


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================================================================
# DEVICE
# ================================================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("GPU detected : YES")
    print("GPU          :", torch.cuda.get_device_name(0))
else:
    DEVICE = torch.device("cpu")
    print("GPU detected : NO")
    print("Fallback     : CPU")


print()
print("=" * 70)
print("WAFERMAMBA FAST LOCALIZATION TRAINING")
print("=" * 70)
print()
print("Project root :", ROOT)
print("Device       :", DEVICE)
print("Epochs       :", EPOCHS)
print("Batch size   :", BATCH_SIZE)
print("Learning rate:", LR)
print("Workers      :", NUM_WORKERS)
print()


# ================================================================
# DYNAMIC MODULE LOADER
# ================================================================

def load_module(path, name):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module: {path}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ================================================================
# LOAD DATASET
# ================================================================

print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

dataset_candidates = [
    os.path.join(ROOT, "dataset.py"),
    os.path.join(ROOT, "data", "dataset.py"),
]

dataset_path = None

for p in dataset_candidates:
    if os.path.exists(p):
        dataset_path = p
        break

if dataset_path is None:
    raise FileNotFoundError(
        "dataset.py was not found.\n"
        "Expected one of:\n"
        + "\n".join(dataset_candidates)
    )

print("Dataset file :", dataset_path)

dataset_module = load_module(
    dataset_path,
    "wafermamba_dataset"
)

if not hasattr(dataset_module, "FinFETDataset"):
    raise ImportError(
        "FinFETDataset class was not found in dataset.py"
    )

FinFETDataset = dataset_module.FinFETDataset

print("Dataset module loaded successfully.")
print("Detected dataset class : FinFETDataset")
print()


# ================================================================
# CREATE DATASETS
# ================================================================

print("=" * 70)
print("CREATING TRAIN / VALIDATION DATASETS")
print("=" * 70)

def create_dataset(split):

    attempts = [
        {"split": split, "image_size": IMAGE_SIZE},
        {"split": split},
        {"root_dir": ROOT, "split": split, "image_size": IMAGE_SIZE},
        {"data_dir": os.path.join(ROOT, "data"), "split": split},
    ]

    last_error = None

    for kwargs in attempts:

        try:
            ds = FinFETDataset(**kwargs)

            print(
                f"Created {split} dataset using arguments: {kwargs}"
            )

            return ds

        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Unable to create {split} dataset.\n"
        f"Last error: {last_error}"
    )


train_dataset = create_dataset("train")
val_dataset   = create_dataset("validation")

print()
print("Train samples :", len(train_dataset))
print("Val samples   :", len(val_dataset))
print()


# ================================================================
# DATALOADERS
# ================================================================

pin_memory = DEVICE.type == "cuda"

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory,
    drop_last=False
)

print("Train batches :", len(train_loader))
print("Val batches   :", len(val_loader))
print()


# ================================================================
# LOAD FULL PIPELINE
# ================================================================

print("=" * 70)
print("LOADING WAFERMAMBA MODEL")
print("=" * 70)

pipeline_path = os.path.join(
    ROOT,
    "models",
    "pipeline_integration.py"
)

pipeline_module = load_module(
    pipeline_path,
    "wafermamba_pipeline"
)

if not hasattr(
    pipeline_module,
    "WaferMambaFullPipeline"
):
    raise ImportError(
        "WaferMambaFullPipeline was not found in "
        "models/pipeline_integration.py"
    )

WaferMambaFullPipeline = (
    pipeline_module.WaferMambaFullPipeline
)

print(
    "Detected model class : WaferMambaFullPipeline"
)

model = WaferMambaFullPipeline().to(DEVICE)

print(
    "Total parameters     :",
    sum(p.numel() for p in model.parameters())
)

print(
    "Trainable parameters :",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

print()


# ================================================================
# OUTPUT EXTRACTION
# ================================================================

def get_images_and_targets(batch):

    reference = None
    search = None
    target = None

    if isinstance(batch, dict):

        reference_keys = [
            "reference",
            "reference_image",
            "ref",
            "ref_image"
        ]

        search_keys = [
            "search",
            "search_image",
            "image",
            "search_img"
        ]

        target_keys = [
            "target",
            "targets",
            "bbox",
            "box",
            "label",
            "labels"
        ]

        for k in reference_keys:
            if k in batch:
                reference = batch[k]
                break

        for k in search_keys:
            if k in batch:
                search = batch[k]
                break

        for k in target_keys:
            if k in batch:
                target = batch[k]
                break

        # Dataset may return individual coordinates.
        if target is None:

            coordinate_keys = [
                "search_x",
                "search_y",
                "search_width",
                "search_height"
            ]

            if all(k in batch for k in coordinate_keys):

                target = torch.stack(
                    [
                        torch.as_tensor(
                            batch[k],
                            dtype=torch.float32
                        )
                        for k in coordinate_keys
                    ],
                    dim=-1
                )

    elif isinstance(batch, (tuple, list)):

        if len(batch) >= 3:

            reference = batch[0]
            search = batch[1]
            target = batch[2]

        elif len(batch) == 2:

            # Common format:
            # (search_image, target)

            search = batch[0]
            target = batch[1]

    if reference is None:
        reference = search

    if reference is None or search is None:
        raise RuntimeError(
            "Unable to identify reference/search images "
            "from dataset batch."
        )

    if target is None:
        raise RuntimeError(
            "Unable to identify [X,Y,W,H] targets "
            "from dataset batch."
        )

    return reference, search, target


# ================================================================
# MODEL OUTPUT EXTRACTION
# ================================================================

def extract_prediction(output):

    if torch.is_tensor(output):

        if output.ndim == 2 and output.shape[-1] == 4:
            return output

        raise RuntimeError(
            f"Unexpected tensor output shape: {output.shape}"
        )

    if isinstance(output, dict):

        keys = [
            "prediction",
            "predictions",
            "bbox",
            "boxes",
            "output",
            "localization"
        ]

        for key in keys:

            if key in output:

                value = output[key]

                if (
                    torch.is_tensor(value)
                    and value.ndim == 2
                    and value.shape[-1] == 4
                ):
                    return value

    if isinstance(output, (tuple, list)):

        for value in output:

            if torch.is_tensor(value):

                if (
                    value.ndim == 2
                    and value.shape[-1] == 4
                ):
                    return value

    raise RuntimeError(
        "Unable to extract [X,Y,W,H] prediction "
        "from model output."
    )


# ================================================================
# FORWARD
# ================================================================

def model_forward(reference, search):

    output = model(
        reference,
        search
    )

    return extract_prediction(output)


# ================================================================
# TARGET NORMALIZATION
# ================================================================

def prepare_target(target):

    target = torch.as_tensor(
        target,
        dtype=torch.float32,
        device=DEVICE
    )

    if target.ndim == 1:
        target = target.unsqueeze(0)

    if target.shape[-1] != 4:
        raise RuntimeError(
            f"Target must have shape [N,4], "
            f"got {target.shape}"
        )

    # Ensure normalized coordinates.
    target = torch.nan_to_num(
        target,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    target = target.clamp(0.0, 1.0)

    return target


# ================================================================
# LOCALIZATION LOSS
# ================================================================

class LocalizationLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.smooth_l1 = nn.SmoothL1Loss(
            beta=0.05
        )

        self.l1 = nn.L1Loss()

    def forward(self, prediction, target):

        prediction = prediction.clamp(
            0.0,
            1.0
        )

        # --------------------------------------------------------
        # Coordinate losses
        # --------------------------------------------------------

        xy_pred = prediction[:, 0:2]
        xy_true = target[:, 0:2]

        wh_pred = prediction[:, 2:4]
        wh_true = target[:, 2:4]

        xy_loss = self.smooth_l1(
            xy_pred,
            xy_true
        )

        wh_loss = self.smooth_l1(
            wh_pred,
            wh_true
        )

        # Extra L1 term stabilizes localization.
        l1_loss = self.l1(
            prediction,
            target
        )

        # --------------------------------------------------------
        # Center distance
        # --------------------------------------------------------

        center_distance = torch.sqrt(
            torch.sum(
                (xy_pred - xy_true) ** 2,
                dim=1
            ) + 1e-8
        ).mean()

        # --------------------------------------------------------
        # Width / height consistency
        # --------------------------------------------------------

        size_loss = torch.mean(
            torch.abs(
                wh_pred - wh_true
            )
        )

        total = (
            2.0 * xy_loss
            + 1.5 * wh_loss
            + 0.5 * l1_loss
            + 0.5 * center_distance
            + 0.5 * size_loss
        )

        return total


criterion = LocalizationLoss().to(DEVICE)


# ================================================================
# OPTIMIZER
# ================================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1,
    min_lr=1e-6
)


# ================================================================
# IOU
# ================================================================

def calculate_iou(pred, target):

    px = pred[:, 0]
    py = pred[:, 1]
    pw = pred[:, 2]
    ph = pred[:, 3]

    tx = target[:, 0]
    ty = target[:, 1]
    tw = target[:, 2]
    th = target[:, 3]

    p_x2 = px + pw
    p_y2 = py + ph

    t_x2 = tx + tw
    t_y2 = ty + th

    ix1 = torch.maximum(px, tx)
    iy1 = torch.maximum(py, ty)

    ix2 = torch.minimum(p_x2, t_x2)
    iy2 = torch.minimum(p_y2, t_y2)

    iw = torch.clamp(
        ix2 - ix1,
        min=0
    )

    ih = torch.clamp(
        iy2 - iy1,
        min=0
    )

    intersection = iw * ih

    area_p = torch.clamp(
        pw,
        min=0
    ) * torch.clamp(
        ph,
        min=0
    )

    area_t = torch.clamp(
        tw,
        min=0
    ) * torch.clamp(
        th,
        min=0
    )

    union = (
        area_p
        + area_t
        - intersection
        + 1e-8
    )

    return intersection / union


# ================================================================
# TRAIN ONE EPOCH
# ================================================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_iou = 0.0
    count = 0

    for batch_idx, batch in enumerate(train_loader):

        reference, search, target = (
            get_images_and_targets(batch)
        )

        reference = reference.to(
            DEVICE,
            non_blocking=True
        )

        search = search.to(
            DEVICE,
            non_blocking=True
        )

        target = prepare_target(target)

        optimizer.zero_grad(
            set_to_none=True
        )

        prediction = model_forward(
            reference,
            search
        )

        prediction = prediction.clamp(
            0.0,
            1.0
        )

        if prediction.shape != target.shape:

            raise RuntimeError(
                f"Prediction/target mismatch: "
                f"{prediction.shape} vs "
                f"{target.shape}"
            )

        loss = criterion(
            prediction,
            target
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        batch_size = target.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        with torch.no_grad():

            iou = calculate_iou(
                prediction,
                target
            ).mean().item()

            total_iou += (
                iou * batch_size
            )

        count += batch_size

        if (
            batch_idx == 0
            or (batch_idx + 1) % 20 == 0
            or (batch_idx + 1) == len(train_loader)
        ):

            print(
                f"  Batch "
                f"{batch_idx + 1:4d}/"
                f"{len(train_loader):4d} "
                f"| Loss {loss.item():.6f} "
                f"| IoU {iou:.4f}"
            )

    return (
        total_loss / max(count, 1),
        total_iou / max(count, 1)
    )


# ================================================================
# VALIDATION
# ================================================================

@torch.no_grad()
def validate():

    model.eval()

    total_loss = 0.0
    total_iou = 0.0
    count = 0

    for batch in val_loader:

        reference, search, target = (
            get_images_and_targets(batch)
        )

        reference = reference.to(
            DEVICE,
            non_blocking=True
        )

        search = search.to(
            DEVICE,
            non_blocking=True
        )

        target = prepare_target(target)

        prediction = model_forward(
            reference,
            search
        )

        prediction = prediction.clamp(
            0.0,
            1.0
        )

        loss = criterion(
            prediction,
            target
        )

        iou = calculate_iou(
            prediction,
            target
        ).mean().item()

        batch_size = target.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_iou += (
            iou * batch_size
        )

        count += batch_size

    return (
        total_loss / max(count, 1),
        total_iou / max(count, 1)
    )


# ================================================================
# CHECKPOINT
# ================================================================

def save_checkpoint(
    path,
    epoch,
    train_loss,
    val_loss,
    val_iou
):

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_iou": val_iou,
            "image_size": IMAGE_SIZE,
        },
        path
    )


# ================================================================
# TRAINING
# ================================================================

print("=" * 70)
print("TRAINING STARTED")
print("=" * 70)
print()

history = []

best_val_loss = float("inf")
best_val_iou = -1.0

for epoch in range(1, EPOCHS + 1):

    print("=" * 70)
    print(
        f"EPOCH {epoch}/{EPOCHS}"
    )
    print("=" * 70)

    train_loss, train_iou = (
        train_one_epoch()
    )

    val_loss, val_iou = validate()

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print()
    print(
        f"Train Loss : {train_loss:.6f}"
    )

    print(
        f"Train IoU  : {train_iou:.6f}"
    )

    print(
        f"Val Loss   : {val_loss:.6f}"
    )

    print(
        f"Val IoU    : {val_iou:.6f}"
    )

    print(
        f"LR         : {current_lr:.8f}"
    )

    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_iou": train_iou,
            "val_loss": val_loss,
            "val_iou": val_iou,
            "learning_rate": current_lr
        }
    )

    # ------------------------------------------------------------
    # Always save latest
    # ------------------------------------------------------------

    save_checkpoint(
        os.path.join(
            LAST_DIR,
            "last_model.pth"
        ),
        epoch,
        train_loss,
        val_loss,
        val_iou
    )

    # ------------------------------------------------------------
    # Best model
    #
    # Primary criterion = validation loss
    # Secondary criterion = IoU
    # ------------------------------------------------------------

    is_best = False

    if val_loss < best_val_loss:

        is_best = True

    elif (
        abs(val_loss - best_val_loss) < 1e-8
        and val_iou > best_val_iou
    ):

        is_best = True

    if is_best:

        best_val_loss = val_loss
        best_val_iou = val_iou

        save_checkpoint(
            os.path.join(
                BEST_DIR,
                "best_model.pth"
            ),
            epoch,
            train_loss,
            val_loss,
            val_iou
        )

        print()
        print(
            "BEST MODEL SAVED"
        )

    print()


# ================================================================
# SAVE TRAINING HISTORY
# ================================================================

history_path = os.path.join(
    ROOT,
    "results"
)

os.makedirs(
    history_path,
    exist_ok=True
)

history_file = os.path.join(
    history_path,
    "training_history.json"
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


# ================================================================
# FINAL
# ================================================================

print("=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print()
print(
    "Best validation loss :",
    best_val_loss
)

print(
    "Best validation IoU  :",
    best_val_iou
)

print()
print(
    "Best checkpoint:"
)

print(
    os.path.join(
        BEST_DIR,
        "best_model.pth"
    )
)

print()
print(
    "Last checkpoint:"
)

print(
    os.path.join(
        LAST_DIR,
        "last_model.pth"
    )
)

print()
print(
    "Training history:"
)

print(
    history_file
)

print()
print("=" * 70)
print("NEXT STEP")
print("=" * 70)
print()
print("Run:")
print()
print("py test_wafermamba.py")
print()