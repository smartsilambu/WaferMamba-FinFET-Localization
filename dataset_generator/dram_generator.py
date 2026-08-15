from PIL import Image
import numpy as np
import csv
from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

SEED = 25

REF_SIZE = 1000
SCALE = 10
LAYOUT_SIZE = REF_SIZE * SCALE

REFERENCE_FILE = "dram_reference.png"
SEARCH_FILE = "dram_search.png"

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "dram"
)

rng = np.random.default_rng(SEED)


# ============================================================
# DRAM LAYOUT
# ============================================================

def create_dram_layout(size):

    img = np.full(
        (size, size),
        68,
        dtype=np.uint8
    )

    # ========================================================
    # WORD LINE / BIT LINE PITCH
    # ========================================================

    word_pitch = 190
    bit_pitch = 190

    # ========================================================
    # HORIZONTAL WORD LINES
    # ========================================================

    for y in range(
        80,
        size,
        word_pitch
    ):

        img[
            max(0, y - 12):
            min(size, y + 12),
            :
        ] = 105

        # Thin highlight
        if y + 3 < size:

            img[
                y - 3:y + 3,
                :
            ] = 125

    # ========================================================
    # VERTICAL BIT LINES
    # ========================================================

    for x in range(
        80,
        size,
        bit_pitch
    ):

        img[
            :,
            max(0, x - 10):
            min(size, x + 10)
        ] = 92

        if x + 3 < size:

            img[
                :,
                x - 3:x + 3
            ] = 118

    # ========================================================
    # MEMORY CELL CONTACTS
    # ========================================================

    for y in range(
        80,
        size,
        word_pitch
    ):

        for x in range(
            80,
            size,
            bit_pitch
        ):

            # Main contact
            yy, xx = np.ogrid[
                max(0, y - 20):
                min(size, y + 21),

                max(0, x - 20):
                min(size, x + 21)
            ]

            mask = (
                (xx - x) ** 2
                +
                (yy - y) ** 2
                <= 12 ** 2
            )

            local = img[
                max(0, y - 20):
                min(size, y + 21),

                max(0, x - 20):
                min(size, x + 21)
            ]

            local[mask] = 190

            img[
                max(0, y - 20):
                min(size, y + 21),

                max(0, x - 20):
                min(size, x + 21)
            ] = local

    # ========================================================
    # SMALL PERIODIC STORAGE-CAPACITOR SHAPES
    # ========================================================

    for y in range(
        175,
        size,
        word_pitch
    ):

        for x in range(
            175,
            size,
            bit_pitch
        ):

            y0 = max(
                0,
                y - 28
            )

            y1 = min(
                size,
                y + 28
            )

            x0 = max(
                0,
                x - 28
            )

            x1 = min(
                size,
                x + 28
            )

            img[
                y0:y1,
                x0:x1
            ] = np.maximum(
                img[
                    y0:y1,
                    x0:x1
                ],
                82
            )

    # ========================================================
    # CENTRAL CROSS / UNIQUE TARGET
    # ========================================================

    cx = size // 2
    cy = size // 2

    # Vertical body
    img[
        cy - 125:
        cy + 125,
        cx - 55:
        cx + 55
    ] = 125

    # Horizontal body
    img[
        cy - 55:
        cy + 55,
        cx - 150:
        cx + 150
    ] = 125

    # Inner region
    img[
        cy - 35:
        cy + 35,
        cx - 100:
        cx + 100
    ] = 140

    # Center contact
    yy, xx = np.ogrid[
        cy - 35:
        cy + 36,

        cx - 35:
        cx + 36
    ]

    mask = (
        (xx - cx) ** 2
        +
        (yy - cy) ** 2
        <= 22 ** 2
    )

    center_patch = img[
        cy - 35:
        cy + 36,

        cx - 35:
        cx + 36
    ]

    center_patch[mask] = 190

    img[
        cy - 35:
        cy + 36,

        cx - 35:
        cx + 36
    ] = center_patch

    return img


# ============================================================
# SEM NOISE
# ============================================================

def process_image(
    img,
    sigma
):

    image = img.astype(
        np.float32
    )

    # Small Gaussian sensor noise
    noise = rng.normal(
        0,
        sigma,
        image.shape
    )

    image += noise

    # Slight contrast variation
    image = (
        image - image.mean()
    ) * 1.05 + image.mean()

    return np.clip(
        image,
        0,
        255
    ).astype(
        np.uint8
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 65)
    print("DRAM DATASET GENERATOR")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reference_dir = (
        OUTPUT_DIR / "reference"
    )

    search_dir = (
        OUTPUT_DIR / "search"
    )

    reference_dir.mkdir(
        exist_ok=True
    )

    search_dir.mkdir(
        exist_ok=True
    )

    # ========================================================
    # CREATE ONE CONTINUOUS DRAM LAYOUT
    # ========================================================

    print(
        "Creating 10000 x 10000 physical DRAM layout..."
    )

    layout = create_dram_layout(
        LAYOUT_SIZE
    )

    # ========================================================
    # REFERENCE CROP
    # ========================================================

    ref_x = 4300
    ref_y = 4300

    reference = layout[
        ref_y:
        ref_y + REF_SIZE,

        ref_x:
        ref_x + REF_SIZE
    ].copy()

    # ========================================================
    # WIDE SEARCH
    # ========================================================

    search = Image.fromarray(
        layout
    ).resize(
        (1000, 1000),
        Image.Resampling.LANCZOS
    )

    search = np.asarray(
        search,
        dtype=np.uint8
    )

    # ========================================================
    # SEM NOISE
    # ========================================================

    reference = process_image(
        reference,
        4.0
    )

    search = process_image(
        search,
        2.8
    )

    # ========================================================
    # SAVE IMAGES
    # ========================================================

    ref_path = (
        reference_dir /
        REFERENCE_FILE
    )

    search_path = (
        search_dir /
        SEARCH_FILE
    )

    Image.fromarray(
        reference
    ).save(
        ref_path
    )

    Image.fromarray(
        search
    ).save(
        search_path
    )

    # ========================================================
    # LABEL
    # ========================================================

    label_path = (
        OUTPUT_DIR /
        "labels.csv"
    )

    search_x = ref_x / SCALE
    search_y = ref_y / SCALE

    with open(
        label_path,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "reference_x",
            "reference_y",
            "search_x",
            "search_y",
            "search_width",
            "search_height"
        ])

        writer.writerow([
            ref_x,
            ref_y,
            search_x,
            search_y,
            100,
            100
        ])

    print()
    print("DRAM COMPLETED")

    print(
        f"Reference : {ref_path}"
    )

    print(
        f"Search    : {search_path}"
    )

    print(
        f"Target    : "
        f"({search_x:.2f}, {search_y:.2f})"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()