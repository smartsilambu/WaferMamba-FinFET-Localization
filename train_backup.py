import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FinFETDataset
from models.wafermamba_model import WaferMambaFinFET


# ============================================================
# WAFERMAMBA FINFET - FAST TRAINING CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------------------
# FAST SETTINGS
# ------------------------------------------------------------

EPOCHS = 5

BATCH_SIZE = 32

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4

VAL_EVERY = 2

IMAGE_SIZE = 224

HEATMAP_SIZE = 14

BOX_WEIGHT = 1.0

HEATMAP_WEIGHT = 2.0

PRINT_EVERY = 50


# ============================================================
# CUDA SETTINGS
# ============================================================

USE_CUDA = torch.cuda.is_available()

USE_AMP = USE_CUDA

if USE_CUDA:

    torch.backends.cudnn.benchmark = True

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
    except Exception:
        pass

    try:
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


# ============================================================
# CPU SETTINGS
# ============================================================

if not USE_CUDA:

    try:

        torch.set_num_threads(
            min(8, torch.get_num_threads())
        )

    except Exception:

        pass


# ============================================================
# DIRECTORIES
# ============================================================

CHECKPOINT_DIR = (
    PROJECT_ROOT / "checkpoints"
)

BEST_DIR = (
    CHECKPOINT_DIR / "best"
)

LAST_DIR = (
    CHECKPOINT_DIR / "last"
)

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "training"
)

BEST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LAST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_CHECKPOINT = (
    BEST_DIR / "best_model.pth"
)

LAST_CHECKPOINT = (
    LAST_DIR / "last_model.pth"
)

HISTORY_FILE = (
    RESULTS_DIR / "training_history.json"
)


# ============================================================
# PRINT CONFIG
# ============================================================

def print_config():

    print()
    print("=" * 70)
    print("WAFERMAMBA FINFET FAST TRAINING")
    print("=" * 70)

    print(
        f"Project root : {PROJECT_ROOT}"
    )

    print(
        f"Device       : {DEVICE}"
    )

    print(
        f"Batch size   : {BATCH_SIZE}"
    )

    print(
        f"Epochs       : {EPOCHS}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    print(
        f"Workers      : {NUM_WORKERS}"
    )

    print(
        f"Validation   : Every {VAL_EVERY} epoch(s)"
    )

    print(
        f"AMP          : {USE_AMP}"
    )

    if USE_CUDA:

        print(
            "GPU          : "
            + torch.cuda.get_device_name(0)
        )

    else:

        print(
            "GPU          : Not available"
        )

    print("=" * 70)


# ============================================================
# DATASET CREATION
# ============================================================

def create_dataset(split):

    print()
    print("=" * 60)

    print(
        f"CREATING DATASET : {split.upper()}"
    )

    print("=" * 60)

    try:

        dataset = FinFETDataset(
            split=split,
            image_size=IMAGE_SIZE
        )

    except TypeError:

        # Compatibility with dataset versions
        # which use mode instead of split.

        dataset = FinFETDataset(
            mode=split,
            image_size=IMAGE_SIZE
        )

    except Exception as error:

        print()
        print(
            "Dataset creation failed."
        )

        print(
            f"Error: {error}"
        )

        raise

    print()
    print(
        "Dataset created successfully"
    )

    print(
        f"Split   : {split}"
    )

    print(
        f"Samples : {len(dataset)}"
    )

    return dataset


# ============================================================
# DATALOADER
# ============================================================

def create_loader(
    dataset,
    shuffle
):

    kwargs = {

        "dataset": dataset,

        "batch_size": BATCH_SIZE,

        "shuffle": shuffle,

        "num_workers": NUM_WORKERS,

        "pin_memory": USE_CUDA
    }

    if NUM_WORKERS > 0:

        kwargs[
            "persistent_workers"
        ] = True

        kwargs[
            "prefetch_factor"
        ] = 2

    return DataLoader(
        **kwargs
    )


# ============================================================
# GET BATCH VALUE
# ============================================================

def get_value(
    batch,
    possible_keys
):

    for key in possible_keys:

        if key in batch:

            return batch[key]

    return None


# ============================================================
# PREPARE BATCH
# ============================================================

def prepare_batch(batch):

    reference = get_value(
        batch,
        [
            "reference",
            "reference_image",
            "ref"
        ]
    )

    search = get_value(
        batch,
        [
            "search",
            "search_image"
        ]
    )

    target = get_value(
        batch,
        [
            "target",
            "label",
            "labels",
            "bbox",
            "box"
        ]
    )

    if reference is None:

        raise KeyError(
            "Reference image not found in dataset batch."
        )

    if search is None:

        raise KeyError(
            "Search image not found in dataset batch."
        )

    if target is None:

        raise KeyError(
            "Target not found in dataset batch."
        )

    reference = reference.to(
        DEVICE,
        non_blocking=USE_CUDA
    )

    search = search.to(
        DEVICE,
        non_blocking=USE_CUDA
    )

    target = target.to(
        DEVICE,
        non_blocking=USE_CUDA
    )

    target = target.float()

    return (
        reference,
        search,
        target
    )


# ============================================================
# HEATMAP TARGET
# ============================================================

def create_heatmap_target(
    target
):

    batch_size = target.shape[0]

    height = HEATMAP_SIZE
    width = HEATMAP_SIZE

    device = target.device

    dtype = target.dtype

    heatmap = torch.zeros(
        batch_size,
        1,
        height,
        width,
        device=device,
        dtype=dtype
    )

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

    grid_y, grid_x = torch.meshgrid(
        torch.arange(
            height,
            device=device,
            dtype=dtype
        ),
        torch.arange(
            width,
            device=device,
            dtype=dtype
        ),
        indexing="ij"
    )

    grid_x = grid_x.unsqueeze(0)

    grid_y = grid_y.unsqueeze(0)

    cx = (
        center_x
        * (width - 1)
    ).view(
        batch_size,
        1,
        1
    )

    cy = (
        center_y
        * (height - 1)
    ).view(
        batch_size,
        1,
        1
    )

    sigma = 1.25

    gaussian = torch.exp(
        -(
            (grid_x - cx) ** 2
            +
            (grid_y - cy) ** 2
        )
        /
        (
            2.0 * sigma * sigma
        )
    )

    gaussian = gaussian / (
        gaussian.sum(
            dim=(1, 2),
            keepdim=True
        )
        + 1e-8
    )

    heatmap[:, 0] = gaussian

    return heatmap


# ============================================================
# NORMALIZE HEATMAP
# ============================================================

def normalize_heatmap(
    heatmap
):

    if heatmap.dim() == 4:

        heatmap = heatmap[:, 0]

    heatmap = torch.clamp(
        heatmap,
        min=1e-8
    )

    heatmap = heatmap / (
        heatmap.sum(
            dim=(1, 2),
            keepdim=True
        )
        + 1e-8
    )

    return heatmap


# ============================================================
# HEATMAP LOSS
# ============================================================

def calculate_heatmap_loss(
    prediction,
    target
):

    prediction = normalize_heatmap(
        prediction
    )

    target = normalize_heatmap(
        target
    )

    loss = -(
        target
        *
        torch.log(
            prediction + 1e-8
        )
    ).sum(
        dim=(1, 2)
    ).mean()

    return loss


# ============================================================
# BOX LOSS
# ============================================================

def calculate_box_loss(
    prediction,
    target
):

    return nn.functional.smooth_l1_loss(
        prediction,
        target
    )


# ============================================================
# IOU
# ============================================================

def calculate_iou(
    prediction,
    target
):

    px1 = prediction[:, 0]

    py1 = prediction[:, 1]

    px2 = (
        prediction[:, 0]
        +
        prediction[:, 2]
    )

    py2 = (
        prediction[:, 1]
        +
        prediction[:, 3]
    )

    tx1 = target[:, 0]

    ty1 = target[:, 1]

    tx2 = (
        target[:, 0]
        +
        target[:, 2]
    )

    ty2 = (
        target[:, 1]
        +
        target[:, 3]
    )

    ix1 = torch.maximum(
        px1,
        tx1
    )

    iy1 = torch.maximum(
        py1,
        ty1
    )

    ix2 = torch.minimum(
        px2,
        tx2
    )

    iy2 = torch.minimum(
        py2,
        ty2
    )

    iw = torch.clamp(
        ix2 - ix1,
        min=0.0
    )

    ih = torch.clamp(
        iy2 - iy1,
        min=0.0
    )

    intersection = iw * ih

    pred_area = (
        torch.clamp(
            prediction[:, 2],
            min=0.0
        )
        *
        torch.clamp(
            prediction[:, 3],
            min=0.0
        )
    )

    target_area = (
        torch.clamp(
            target[:, 2],
            min=0.0
        )
        *
        torch.clamp(
            target[:, 3],
            min=0.0
        )
    )

    union = (
        pred_area
        +
        target_area
        -
        intersection
    )

    return intersection / (
        union + 1e-8
    )


# ============================================================
# MODEL OUTPUT EXTRACTION
# ============================================================

def extract_output(
    output
):

    prediction = None

    matching_map = None

    # --------------------------------------------------------
    # Dictionary output
    # --------------------------------------------------------

    if isinstance(
        output,
        dict
    ):

        for key in [
            "prediction",
            "predictions",
            "bbox",
            "box",
            "boxes",
            "output"
        ]:

            if key in output:

                value = output[key]

                if torch.is_tensor(value):

                    if (
                        value.dim() == 2
                        and
                        value.shape[-1] == 4
                    ):

                        prediction = value

                        break

        for key in [
            "matching_map",
            "heatmap",
            "matching",
            "spatial_map"
        ]:

            if key in output:

                value = output[key]

                if torch.is_tensor(value):

                    if value.dim() == 4:

                        matching_map = value

                        break

    # --------------------------------------------------------
    # Tensor output
    # --------------------------------------------------------

    elif torch.is_tensor(output):

        if (
            output.dim() == 2
            and
            output.shape[-1] == 4
        ):

            prediction = output

    # --------------------------------------------------------
    # Tuple/list output
    # --------------------------------------------------------

    elif isinstance(
        output,
        (tuple, list)
    ):

        for value in output:

            if not torch.is_tensor(value):

                continue

            if (
                value.dim() == 2
                and
                value.shape[-1] == 4
            ):

                prediction = value

            elif value.dim() == 4:

                if (
                    value.shape[1] == 1
                    and
                    value.shape[2] == 14
                    and
                    value.shape[3] == 14
                ):

                    matching_map = value

    if prediction is None:

        raise RuntimeError(
            "Model did not return a [B,4] prediction."
        )

    return (
        prediction,
        matching_map
    )


# ============================================================
# FORWARD
# ============================================================

def model_forward(
    model,
    reference,
    search
):

    output = model(
        reference,
        search
    )

    return extract_output(
        output
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler
):

    model.train()

    total_loss = 0.0

    total_box_loss = 0.0

    total_heatmap_loss = 0.0

    total_iou = 0.0

    total_samples = 0

    for batch_index, batch in enumerate(
        loader,
        start=1
    ):

        reference, search, target = (
            prepare_batch(batch)
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # AMP
        # ----------------------------------------------------

        if USE_AMP:

            with torch.cuda.amp.autocast():

                prediction, matching_map = (
                    model_forward(
                        model,
                        reference,
                        search
                    )
                )

                prediction = torch.clamp(
                    prediction,
                    0.0,
                    1.0
                )

                current_box_loss = (
                    calculate_box_loss(
                        prediction,
                        target
                    )
                )

                if matching_map is not None:

                    heatmap_target = (
                        create_heatmap_target(
                            target
                        )
                    )

                    current_heatmap_loss = (
                        calculate_heatmap_loss(
                            matching_map,
                            heatmap_target
                        )
                    )

                else:

                    current_heatmap_loss = (
                        torch.zeros(
                            (),
                            device=DEVICE
                        )
                    )

                loss = (
                    BOX_WEIGHT
                    * current_box_loss
                    +
                    HEATMAP_WEIGHT
                    * current_heatmap_loss
                )

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            scaler.step(
                optimizer
            )

            scaler.update()

        # ----------------------------------------------------
        # CPU
        # ----------------------------------------------------

        else:

            prediction, matching_map = (
                model_forward(
                    model,
                    reference,
                    search
                )
            )

            prediction = torch.clamp(
                prediction,
                0.0,
                1.0
            )

            current_box_loss = (
                calculate_box_loss(
                    prediction,
                    target
                )
            )

            if matching_map is not None:

                heatmap_target = (
                    create_heatmap_target(
                        target
                    )
                )

                current_heatmap_loss = (
                    calculate_heatmap_loss(
                        matching_map,
                        heatmap_target
                    )
                )

            else:

                current_heatmap_loss = (
                    torch.zeros(
                        (),
                        device=DEVICE
                    )
                )

            loss = (
                BOX_WEIGHT
                * current_box_loss
                +
                HEATMAP_WEIGHT
                * current_heatmap_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        batch_size = target.shape[0]

        with torch.no_grad():

            iou = calculate_iou(
                prediction,
                target
            )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_box_loss += (
            current_box_loss.item()
            * batch_size
        )

        total_heatmap_loss += (
            current_heatmap_loss.item()
            * batch_size
        )

        total_iou += (
            iou.sum().item()
        )

        total_samples += batch_size

        if (
            batch_index == 1
            or
            batch_index % PRINT_EVERY == 0
            or
            batch_index == len(loader)
        ):

            print(
                f"Batch {batch_index:4d}/"
                f"{len(loader):4d} | "
                f"Loss: {loss.item():.5f} | "
                f"IoU: {iou.mean().item():.5f}"
            )

    return {

        "loss":
            total_loss / total_samples,

        "box_loss":
            total_box_loss / total_samples,

        "heatmap_loss":
            total_heatmap_loss / total_samples,

        "iou":
            total_iou / total_samples
    }


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader
):

    model.eval()

    total_loss = 0.0

    total_box_loss = 0.0

    total_heatmap_loss = 0.0

    total_iou = 0.0

    total_xy_error = 0.0

    total_samples = 0

    for batch in loader:

        reference, search, target = (
            prepare_batch(batch)
        )

        if USE_AMP:

            with torch.cuda.amp.autocast():

                prediction, matching_map = (
                    model_forward(
                        model,
                        reference,
                        search
                    )
                )

        else:

            prediction, matching_map = (
                model_forward(
                    model,
                    reference,
                    search
                )
            )

        prediction = torch.clamp(
            prediction,
            0.0,
            1.0
        )

        current_box_loss = (
            calculate_box_loss(
                prediction,
                target
            )
        )

        if matching_map is not None:

            heatmap_target = (
                create_heatmap_target(
                    target
                )
            )

            current_heatmap_loss = (
                calculate_heatmap_loss(
                    matching_map,
                    heatmap_target
                )
            )

        else:

            current_heatmap_loss = (
                torch.zeros(
                    (),
                    device=DEVICE
                )
            )

        loss = (
            BOX_WEIGHT
            * current_box_loss
            +
            HEATMAP_WEIGHT
            * current_heatmap_loss
        )

        batch_size = target.shape[0]

        iou = calculate_iou(
            prediction,
            target
        )

        xy_error = torch.abs(
            prediction[:, :2]
            -
            target[:, :2]
        ).mean(
            dim=1
        )

        total_loss += (
            loss.item()
            * batch_size
        )

        total_box_loss += (
            current_box_loss.item()
            * batch_size
        )

        total_heatmap_loss += (
            current_heatmap_loss.item()
            * batch_size
        )

        total_iou += (
            iou.sum().item()
        )

        total_xy_error += (
            xy_error.sum().item()
        )

        total_samples += batch_size

    return {

        "loss":
            total_loss / total_samples,

        "box_loss":
            total_box_loss / total_samples,

        "heatmap_loss":
            total_heatmap_loss / total_samples,

        "iou":
            total_iou / total_samples,

        "xy_mae":
            total_xy_error / total_samples
    }


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    train_metrics,
    val_metrics,
    best_metric
):

    checkpoint = {

        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "training_loss":
            train_metrics["loss"],

        "validation_loss":
            val_metrics["loss"],

        "train_metrics":
            train_metrics,

        "validation_metrics":
            val_metrics,

        "best_metric":
            best_metric
    }

    torch.save(
        checkpoint,
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print_config()

    # ========================================================
    # DATASETS
    # ========================================================

    train_dataset = create_dataset(
        "train"
    )

    try:

        val_dataset = create_dataset(
            "val"
        )

    except Exception:

        print()
        print(
            "Trying validation split..."
        )

        val_dataset = create_dataset(
            "validation"
        )

    train_loader = create_loader(
        train_dataset,
        shuffle=True
    )

    val_loader = create_loader(
        val_dataset,
        shuffle=False
    )

    print()
    print(
        f"Train samples      : "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation samples : "
        f"{len(val_dataset)}"
    )

    print(
        f"Train batches      : "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches : "
        f"{len(val_loader)}"
    )

    # ========================================================
    # MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("CREATING WAFERMAMBA FINFET MODEL")
    print("=" * 70)

    model = WaferMambaFinFET().to(
        DEVICE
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
        f"Total parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    )

    # ========================================================
    # AMP SCALER
    # ========================================================

    if USE_AMP:

        scaler = torch.cuda.amp.GradScaler()

    else:

        scaler = None

    # ========================================================
    # HISTORY
    # ========================================================

    history = []

    best_metric = float("inf")

    best_epoch = 0

    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("=" * 70)
    print("FAST TRAINING STARTED")
    print("=" * 70)

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        start_time = time.time()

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

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        validate_now = (
            epoch == 1
            or
            epoch % VAL_EVERY == 0
            or
            epoch == EPOCHS
        )

        if validate_now:

            print()
            print(
                "Running validation..."
            )

            val_metrics = validate(
                model,
                val_loader
            )

            scheduler.step(
                val_metrics["loss"]
            )

            current_metric = (
                val_metrics["xy_mae"]
            )

        else:

            val_metrics = {

                "loss": float("nan"),

                "box_loss": float("nan"),

                "heatmap_loss": float("nan"),

                "iou": float("nan"),

                "xy_mae": float("nan")
            }

            current_metric = float("inf")

        elapsed = (
            time.time()
            - start_time
        )

        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        print()
        print(
            "-" * 70
        )

        print(
            f"Epoch {epoch} completed"
        )

        print(
            f"Train Loss : "
            f"{train_metrics['loss']:.6f}"
        )

        print(
            f"Train IoU  : "
            f"{train_metrics['iou']:.6f}"
        )

        if validate_now:

            print(
                f"Val Loss   : "
                f"{val_metrics['loss']:.6f}"
            )

            print(
                f"Val IoU    : "
                f"{val_metrics['iou']:.6f}"
            )

            print(
                f"Val XY MAE : "
                f"{val_metrics['xy_mae']:.6f}"
            )

        else:

            print(
                "Validation : SKIPPED"
            )

        print(
            f"Time       : "
            f"{elapsed:.2f} sec"
        )

        print(
            "-" * 70
        )

        # ----------------------------------------------------
        # LAST CHECKPOINT
        # ----------------------------------------------------

        save_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            epoch,
            train_metrics,
            val_metrics,
            best_metric
        )

        # ----------------------------------------------------
        # BEST CHECKPOINT
        # ----------------------------------------------------

        if (
            validate_now
            and
            current_metric < best_metric
        ):

            best_metric = current_metric

            best_epoch = epoch

            save_checkpoint(
                BEST_CHECKPOINT,
                model,
                optimizer,
                scheduler,
                epoch,
                train_metrics,
                val_metrics,
                best_metric
            )

            print()
            print(
                "BEST MODEL SAVED"
            )

            print(
                BEST_CHECKPOINT
            )

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch":
                epoch,

            "train_loss":
                train_metrics["loss"],

            "train_box_loss":
                train_metrics["box_loss"],

            "train_heatmap_loss":
                train_metrics["heatmap_loss"],

            "train_iou":
                train_metrics["iou"],

            "val_loss":
                val_metrics["loss"],

            "val_iou":
                val_metrics["iou"],

            "val_xy_mae":
                val_metrics["xy_mae"],

            "time_seconds":
                elapsed
        })

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_data = {

        "device":
            str(DEVICE),

        "epochs":
            EPOCHS,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "num_workers":
            NUM_WORKERS,

        "validation_every":
            VAL_EVERY,

        "best_epoch":
            best_epoch,

        "best_xy_mae":
            best_metric,

        "history":
            history
    }

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history_data,
            file,
            indent=4,
            allow_nan=True
        )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 70)
    print("FAST TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"Best epoch : {best_epoch}"
    )

    print(
        f"Best XY MAE: {best_metric:.6f}"
    )

    print()
    print(
        "Best checkpoint:"
    )

    print(
        BEST_CHECKPOINT
    )

    print()
    print(
        "Last checkpoint:"
    )

    print(
        LAST_CHECKPOINT
    )

    print()
    print(
        "Training history:"
    )

    print(
        HISTORY_FILE
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()