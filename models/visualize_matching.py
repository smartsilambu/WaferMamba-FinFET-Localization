import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

from dataset import FinFETDataset
from models.wafermamba_model import WaferMambaFinFET


# ============================================================
# PATHS
# ============================================================

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "test"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "matching_visualizations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_SAMPLES = 10

IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# IMAGE CONVERSION
# ============================================================

def tensor_to_image(tensor):

    image = tensor.detach().cpu().numpy()

    if image.ndim == 3:
        image = image[0]

    image = np.clip(
        image,
        0.0,
        1.0
    )

    return image


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("LOADING WAFERMAMBA MODEL")
    print("=" * 70)

    print()
    print("Device     :", DEVICE)
    print(
        "Checkpoint :",
        CHECKPOINT_PATH
    )

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            "\nCheckpoint not found:\n"
            f"{CHECKPOINT_PATH}"
        )

    model = WaferMambaFinFET()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Support checkpoint dictionary
    # --------------------------------------------------------

    if (
        isinstance(checkpoint, dict)
        and
        "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model = model.to(DEVICE)

    model.eval()

    print()
    print("Model loaded successfully.")

    return model


# ============================================================
# FIND DATASET
# ============================================================

def create_test_dataset():

    print()
    print("=" * 70)
    print("LOADING FINFET TEST DATASET")
    print("=" * 70)

    # --------------------------------------------------------
    # Try the same dataset interface used by dataset.py
    # --------------------------------------------------------

    try:

        dataset = FinFETDataset(
            split="test"
        )

    except TypeError:

        try:

            dataset = FinFETDataset(
                split="test",
                root_dir=PROJECT_ROOT / "data"
            )

        except TypeError:

            dataset = FinFETDataset(
                str(
                    PROJECT_ROOT
                    / "data"
                    / "test"
                )
            )

    print()
    print(
        "Test samples :",
        len(dataset)
    )

    return dataset


# ============================================================
# EXTRACT SAMPLE INFORMATION
# ============================================================

def get_sample_name(sample, index):

    # --------------------------------------------------------
    # Try metadata
    # --------------------------------------------------------

    if isinstance(sample, dict):

        for key in [
            "search_name",
            "search_image",
            "filename",
            "image_name"
        ]:

            if key in sample:

                value = sample[key]

                if isinstance(
                    value,
                    str
                ):

                    return Path(
                        value
                    ).name

    return f"sample_{index:05d}.png"


# ============================================================
# DRAW BOX
# ============================================================

def draw_box(
    ax,
    box,
    label,
    linewidth=2
):

    x = float(box[0])

    y = float(box[1])

    w = float(box[2])

    h = float(box[3])

    rect = plt.Rectangle(
        (
            x,
            y
        ),
        w,
        h,
        fill=False,
        linewidth=linewidth
    )

    ax.add_patch(rect)

    ax.text(
        x,
        max(
            y - 4,
            2
        ),
        label,
        fontsize=9,
        backgroundcolor="white"
    )


# ============================================================
# CREATE VISUALIZATION
# ============================================================

def visualize_sample(
    model,
    sample,
    index
):

    # --------------------------------------------------------
    # Read sample
    # --------------------------------------------------------

    if not isinstance(
        sample,
        dict
    ):

        raise TypeError(
            "FinFETDataset must return "
            "a dictionary."
        )

    # --------------------------------------------------------
    # Input tensors
    # --------------------------------------------------------

    reference = sample[
        "reference"
    ].unsqueeze(0).to(
        DEVICE
    )

    search = sample[
        "search"
    ].unsqueeze(0).to(
        DEVICE
    )

    target = sample[
        "target"
    ]

    # --------------------------------------------------------
    # Model inference
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            reference,
            search
        )

    # --------------------------------------------------------
    # Extract
    # --------------------------------------------------------

    matching_map = outputs[
        "matching_map"
    ][0, 0]

    prediction = outputs[
        "prediction"
    ][0]

    # --------------------------------------------------------
    # Convert
    # --------------------------------------------------------

    reference_image = tensor_to_image(
        sample["reference"]
    )

    search_image = tensor_to_image(
        sample["search"]
    )

    heatmap = (
        matching_map
        .detach()
        .cpu()
        .numpy()
    )

    prediction = (
        prediction
        .detach()
        .cpu()
        .numpy()
    )

    target = (
        target
        .detach()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Normalized coordinates -> pixels
    # --------------------------------------------------------

    pred_box = np.array([
        prediction[0] * IMAGE_SIZE,
        prediction[1] * IMAGE_SIZE,
        prediction[2] * IMAGE_SIZE,
        prediction[3] * IMAGE_SIZE
    ])

    target_box = np.array([
        target[0] * IMAGE_SIZE,
        target[1] * IMAGE_SIZE,
        target[2] * IMAGE_SIZE,
        target[3] * IMAGE_SIZE
    ])

    # --------------------------------------------------------
    # Heatmap location
    # --------------------------------------------------------

    peak_index = np.argmax(
        heatmap
    )

    peak_y, peak_x = np.unravel_index(
        peak_index,
        heatmap.shape
    )

    peak_x_pixel = (
        peak_x
        /
        heatmap.shape[1]
        *
        IMAGE_SIZE
    )

    peak_y_pixel = (
        peak_y
        /
        heatmap.shape[0]
        *
        IMAGE_SIZE
    )

    # ========================================================
    # PRINT SAMPLE INFORMATION
    # ========================================================

    print()
    print(
        f"Sample {index + 1}"
    )

    print(
        "Prediction :",
        prediction
    )

    print(
        "Ground truth:",
        target
    )

    print(
        "Heatmap peak:",
        f"({peak_x}, {peak_y})"
    )

    print(
        "Peak pixel  :",
        f"({peak_x_pixel:.2f}, "
        f"{peak_y_pixel:.2f})"
    )

    # ========================================================
    # FIGURE
    # ========================================================

    fig = plt.figure(
        figsize=(15, 5)
    )

    # --------------------------------------------------------
    # Reference
    # --------------------------------------------------------

    ax1 = fig.add_subplot(
        1,
        3,
        1
    )

    ax1.imshow(
        reference_image,
        cmap="gray"
    )

    ax1.set_title(
        "Reference Image"
    )

    ax1.axis("off")

    # --------------------------------------------------------
    # Search + boxes
    # --------------------------------------------------------

    ax2 = fig.add_subplot(
        1,
        3,
        2
    )

    ax2.imshow(
        search_image,
        cmap="gray"
    )

    draw_box(
        ax2,
        target_box,
        "Ground Truth",
        linewidth=2
    )

    draw_box(
        ax2,
        pred_box,
        "Prediction",
        linewidth=2
    )

    ax2.set_title(
        "Search Image\n"
        "GT vs Prediction"
    )

    ax2.axis("off")

    # --------------------------------------------------------
    # Matching heatmap
    # --------------------------------------------------------

    ax3 = fig.add_subplot(
        1,
        3,
        3
    )

    ax3.imshow(
        search_image,
        cmap="gray"
    )

    ax3.imshow(
        heatmap,
        cmap="jet",
        alpha=0.55,
        extent=(
            0,
            IMAGE_SIZE,
            IMAGE_SIZE,
            0
        )
    )

    ax3.scatter(
        peak_x_pixel,
        peak_y_pixel,
        marker="x",
        s=100,
        linewidths=3
    )

    ax3.set_title(
        "Spatial Matching Heatmap"
    )

    ax3.axis("off")

    # --------------------------------------------------------
    # Main title
    # --------------------------------------------------------

    fig.suptitle(
        f"FinFET Matching Visualization "
        f"- Sample {index + 1}",
        fontsize=14
    )

    plt.tight_layout()

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR
        /
        f"matching_{index + 1:03d}.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )

    print(
        "Saved:",
        output_file
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("FINFET MATCHING VISUALIZATION")
    print("=" * 70)

    print()
    print(
        "Output directory:"
    )

    print(
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    dataset = create_test_dataset()

    # --------------------------------------------------------
    # Number of samples
    # --------------------------------------------------------

    number_of_samples = min(
        NUM_SAMPLES,
        len(dataset)
    )

    print()
    print(
        "Visualizing :",
        number_of_samples,
        "samples"
    )

    # --------------------------------------------------------
    # Generate visualizations
    # --------------------------------------------------------

    for index in range(
        number_of_samples
    ):

        sample = dataset[index]

        visualize_sample(
            model,
            sample,
            index
        )

    # --------------------------------------------------------
    # Completed
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETED")
    print("=" * 70)

    print()
    print(
        "Images saved in:"
    )

    print(
        OUTPUT_DIR
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()