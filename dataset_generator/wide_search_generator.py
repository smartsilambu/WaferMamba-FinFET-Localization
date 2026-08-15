import cv2
import numpy as np
from pathlib import Path
import csv


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 1000
NUMBER_OF_IMAGES = 50

OUTPUT_FOLDER = "final_search_dataset"

# ------------------------------------------------------------
# PLUS / DIE POSITION
# ------------------------------------------------------------

PLUS_X = 450
PLUS_Y = 450

PLUS_WIDTH = 210
PLUS_HEIGHT = 210

# ============================================================
# INPUT IMAGE
# ============================================================

INPUT_BACKGROUND = "search_background.png"


# ============================================================
# LOAD FIRST IMAGE
# ============================================================

def load_background():

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    image_path = (
        project_root
        / "dataset_generator"
        / INPUT_BACKGROUND
    )

    if not image_path.exists():

        raise FileNotFoundError(
            "\nBackground image not found!\n\n"
            f"Put your first image here:\n"
            f"{image_path}\n"
        )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise RuntimeError(
            "Could not read background image."
        )

    # --------------------------------------------------------
    # Convert to 1000 x 1000
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        ),
        interpolation=cv2.INTER_NEAREST
    )

    return image


# ============================================================
# ADD ONLY ONE PLUS SYMBOL
# ============================================================

def add_single_plus(image):

    result = image.copy()

    # ========================================================
    # CENTER
    # ========================================================

    center_x = (
        PLUS_X +
        PLUS_WIDTH // 2
    )

    center_y = (
        PLUS_Y +
        PLUS_HEIGHT // 2
    )

    # ========================================================
    # PLUS DIMENSIONS
    # ========================================================

    horizontal_width = 210
    horizontal_height = 75

    vertical_width = 75
    vertical_height = 210

    # ========================================================
    # PLUS COLOR
    # ========================================================

    plus_gray = 125

    # ========================================================
    # HORIZONTAL ARM
    # ========================================================

    x1 = (
        center_x -
        horizontal_width // 2
    )

    y1 = (
        center_y -
        horizontal_height // 2
    )

    x2 = (
        center_x +
        horizontal_width // 2
    )

    y2 = (
        center_y +
        horizontal_height // 2
    )

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        plus_gray,
        -1
    )

    # ========================================================
    # VERTICAL ARM
    # ========================================================

    x1 = (
        center_x -
        vertical_width // 2
    )

    y1 = (
        center_y -
        vertical_height // 2
    )

    x2 = (
        center_x +
        vertical_width // 2
    )

    y2 = (
        center_y +
        vertical_height // 2
    )

    cv2.rectangle(
        result,
        (x1, y1),
        (x2, y2),
        plus_gray,
        -1
    )

    # ========================================================
    # CENTER CIRCLE
    # ========================================================

    cv2.circle(
        result,
        (
            center_x,
            center_y
        ),
        23,
        175,
        -1
    )

    return result


# ============================================================
# ADD SMALL SEMICONDUCTOR CONTACT STRUCTURE
# ============================================================

def add_plus_connection(image):

    result = image.copy()

    center_x = (
        PLUS_X +
        PLUS_WIDTH // 2
    )

    center_y = (
        PLUS_Y +
        PLUS_HEIGHT // 2
    )

    # ========================================================
    # TOP CONNECTION
    # ========================================================

    cv2.rectangle(
        result,

        (
            center_x - 38,
            center_y - 105
        ),

        (
            center_x + 38,
            center_y - 50
        ),

        125,

        -1
    )

    # ========================================================
    # BOTTOM CONNECTION
    # ========================================================

    cv2.rectangle(
        result,

        (
            center_x - 38,
            center_y + 50
        ),

        (
            center_x + 38,
            center_y + 105
        ),

        125,

        -1
    )

    return result


# ============================================================
# CREATE FINAL IMAGE
# ============================================================

def create_final_image():

    # --------------------------------------------------------
    # Load FIRST image
    # --------------------------------------------------------

    background = load_background()

    # --------------------------------------------------------
    # Add ONLY ONE plus
    # --------------------------------------------------------

    output = add_single_plus(
        background
    )

    # --------------------------------------------------------
    # Add top/bottom connections
    # --------------------------------------------------------

    output = add_plus_connection(
        output
    )

    return output


# ============================================================
# GENERATE DATASET
# ============================================================

def generate_dataset():

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    # ========================================================
    # OUTPUT FOLDERS
    # ========================================================

    output_dir = (
        project_root
        / "data"
        / OUTPUT_FOLDER
    )

    search_dir = (
        output_dir
        / "search"
    )

    search_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # CREATE MASTER IMAGE
    # ========================================================

    master_image = create_final_image()

    # ========================================================
    # LABEL CSV
    # ========================================================

    labels_file = (
        output_dir
        / "labels.csv"
    )

    fields = [
        "image_id",
        "image_name",
        "center_x",
        "center_y",
        "top_left_x",
        "top_left_y",
        "width",
        "height"
    ]

    # ========================================================
    # WRITE DATA
    # ========================================================

    with open(
        labels_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        # ----------------------------------------------------
        # Generate 50 identical images
        # ----------------------------------------------------

        for i in range(
            1,
            NUMBER_OF_IMAGES + 1
        ):

            image_name = (
                f"search_{i:04d}.png"
            )

            image_path = (
                search_dir
                / image_name
            )

            # ------------------------------------------------
            # SAME IMAGE EVERY TIME
            # ------------------------------------------------

            cv2.imwrite(
                str(image_path),
                master_image
            )

            # ------------------------------------------------
            # LABEL
            # ------------------------------------------------

            center_x = (
                PLUS_X +
                PLUS_WIDTH // 2
            )

            center_y = (
                PLUS_Y +
                PLUS_HEIGHT // 2
            )

            writer.writerow(
                {
                    "image_id":
                        i,

                    "image_name":
                        image_name,

                    "center_x":
                        center_x,

                    "center_y":
                        center_y,

                    "top_left_x":
                        PLUS_X,

                    "top_left_y":
                        PLUS_Y,

                    "width":
                        PLUS_WIDTH,

                    "height":
                        PLUS_HEIGHT
                }
            )

            print(
                f"[{i:02d}/{NUMBER_OF_IMAGES}] "
                f"Created {image_name}"
            )

    # ========================================================
    # DONE
    # ========================================================

    print()
    print("=" * 65)
    print("DATASET GENERATION COMPLETED")
    print("=" * 65)

    print(
        f"Images : {NUMBER_OF_IMAGES}"
    )

    print(
        f"Size   : "
        f"{IMAGE_SIZE} x {IMAGE_SIZE}"
    )

    print(
        f"Plus   : ONE ONLY"
    )

    print(
        f"Center : "
        f"({PLUS_X + PLUS_WIDTH // 2}, "
        f"{PLUS_Y + PLUS_HEIGHT // 2})"
    )

    print(
        f"Output : {output_dir}"
    )

    print(
        f"Labels : {labels_file}"
    )

    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    generate_dataset()