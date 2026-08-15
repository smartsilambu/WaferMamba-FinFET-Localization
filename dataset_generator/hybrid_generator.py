import numpy as np
import cv2
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_WIDTH = 1000
IMAGE_HEIGHT = 1000

NUMBER_OF_IMAGES = 5000

STARTING_SEED = 100000


# ============================================================
# DRAW DRAM REGION
# ============================================================

def draw_dram_region(
    image,
    x_start,
    y_start,
    x_end,
    y_end,
    rng
):
    """
    Draw a DRAM-style pattern inside a selected region.

    DRAM:
        - Horizontal word lines
        - Vertical bit lines
        - Contact / via dots
    """

    width = x_end - x_start
    height = y_end - y_start

    # Random parameters
    spacing_x = int(
        rng.integers(30, 55)
    )

    spacing_y = int(
        rng.integers(30, 55)
    )

    line_thickness = int(
        rng.integers(2, 5)
    )

    line_intensity = int(
        rng.integers(160, 220)
    )

    contact_radius = int(
        rng.integers(3, 7)
    )

    contact_intensity = int(
        rng.integers(225, 256)
    )

    # --------------------------------------------------------
    # Horizontal word lines
    # --------------------------------------------------------

    start_y = int(
        rng.integers(5, spacing_y)
    )

    y_positions = []

    for y in range(
        start_y,
        height,
        spacing_y
    ):

        yy = int(
            np.clip(
                y + int(rng.integers(-2, 3)),
                0,
                height - 1
            )
        )

        y_positions.append(yy)

        cv2.line(
            image,
            (x_start, y_start + yy),
            (x_end - 1, y_start + yy),
            line_intensity,
            line_thickness
        )

    # --------------------------------------------------------
    # Vertical bit lines
    # --------------------------------------------------------

    start_x = int(
        rng.integers(5, spacing_x)
    )

    x_positions = []

    for x in range(
        start_x,
        width,
        spacing_x
    ):

        xx = int(
            np.clip(
                x + int(rng.integers(-2, 3)),
                0,
                width - 1
            )
        )

        x_positions.append(xx)

        cv2.line(
            image,
            (x_start + xx, y_start),
            (x_start + xx, y_end - 1),
            line_intensity,
            line_thickness
        )

    # --------------------------------------------------------
    # Contacts / vias
    # --------------------------------------------------------

    for yy in y_positions:

        for xx in x_positions:

            cx = int(
                np.clip(
                    xx + int(rng.integers(-2, 3)),
                    0,
                    width - 1
                )
            )

            cy = int(
                np.clip(
                    yy + int(rng.integers(-2, 3)),
                    0,
                    height - 1
                )
            )

            cv2.circle(
                image,
                (
                    x_start + cx,
                    y_start + cy
                ),
                contact_radius,
                contact_intensity,
                -1
            )


# ============================================================
# DRAW FINFET REGION
# ============================================================

def draw_finfet_region(
    image,
    x_start,
    y_start,
    x_end,
    y_end,
    rng
):
    """
    Draw a FinFET-style pattern inside a selected region.

    FinFET:
        - Parallel vertical fins
        - Horizontal gate bars
    """

    width = x_end - x_start
    height = y_end - y_start

    # Random parameters
    fin_spacing = int(
        rng.integers(15, 30)
    )

    fin_thickness = int(
        rng.integers(2, 5)
    )

    gate_thickness = int(
        rng.integers(4, 9)
    )

    fin_intensity = int(
        rng.integers(165, 225)
    )

    gate_intensity = int(
        rng.integers(195, 245)
    )

    # --------------------------------------------------------
    # Vertical fins
    # --------------------------------------------------------

    start_x = int(
        rng.integers(5, fin_spacing)
    )

    fin_positions = []

    for x in range(
        start_x,
        width,
        fin_spacing
    ):

        xx = int(
            np.clip(
                x + int(rng.integers(-2, 3)),
                0,
                width - 1
            )
        )

        fin_positions.append(xx)

        cv2.line(
            image,
            (x_start + xx, y_start),
            (x_start + xx, y_end - 1),
            fin_intensity,
            fin_thickness
        )

    # --------------------------------------------------------
    # Horizontal gates
    # --------------------------------------------------------

    number_of_gates = int(
        rng.integers(1, 3)
    )

    gate_positions = []

    for _ in range(
        number_of_gates
    ):

        gate_y = int(
            rng.integers(
                height // 5,
                4 * height // 5
            )
        )

        gate_positions.append(
            gate_y
        )

        cv2.line(
            image,
            (x_start, y_start + gate_y),
            (x_end - 1, y_start + gate_y),
            gate_intensity,
            gate_thickness
        )

    # --------------------------------------------------------
    # Fin-gate intersections
    # --------------------------------------------------------

    for gate_y in gate_positions:

        for fin_x in fin_positions:

            if rng.random() < 0.85:

                cv2.circle(
                    image,
                    (
                        x_start + fin_x,
                        y_start + gate_y
                    ),
                    int(
                        rng.integers(2, 5)
                    ),
                    255,
                    -1
                )


# ============================================================
# GENERATE ONE HYBRID IMAGE
# ============================================================

def generate_hybrid_image(
    width=1000,
    height=1000,
    seed=None
):

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # Background
    # --------------------------------------------------------

    background = int(
        rng.integers(20, 50)
    )

    image = np.full(
        (height, width),
        background,
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # Background texture
    # --------------------------------------------------------

    texture = rng.normal(
        0,
        rng.uniform(1.5, 4.0),
        (height, width)
    )

    image = (
        image.astype(np.float32)
        + texture
    )

    image = np.clip(
        image,
        0,
        255
    ).astype(np.uint8)

    # ========================================================
    # RANDOM HYBRID LAYOUT
    # ========================================================

    # Random split position
    split = int(
        rng.integers(
            int(width * 0.35),
            int(width * 0.65)
        )
    )

    # Random orientation
    orientation = int(
        rng.integers(0, 2)
    )

    if orientation == 0:

        # ----------------------------------------------------
        # Left = DRAM
        # Right = FinFET
        # ----------------------------------------------------

        draw_dram_region(
            image,
            0,
            0,
            split,
            height,
            rng
        )

        draw_finfet_region(
            image,
            split,
            0,
            width,
            height,
            rng
        )

    else:

        # ----------------------------------------------------
        # Left = FinFET
        # Right = DRAM
        # ----------------------------------------------------

        draw_finfet_region(
            image,
            0,
            0,
            split,
            height,
            rng
        )

        draw_dram_region(
            image,
            split,
            0,
            width,
            height,
            rng
        )

    # ========================================================
    # ADD SMALL TRANSITION REGION
    # ========================================================

    transition_width = int(
        rng.integers(5, 15)
    )

    transition_start = max(
        0,
        split - transition_width // 2
    )

    transition_end = min(
        width,
        split + transition_width // 2
    )

    # Slight boundary variation
    cv2.rectangle(
        image,
        (
            transition_start,
            0
        ),
        (
            transition_end,
            height - 1
        ),
        int(
            rng.integers(70, 130)
        ),
        1
    )

    # ========================================================
    # RANDOM DEFECTS
    # ========================================================

    defect_count = int(
        rng.integers(10, 30)
    )

    for _ in range(
        defect_count
    ):

        x = int(
            rng.integers(
                0,
                width
            )
        )

        y = int(
            rng.integers(
                0,
                height
            )
        )

        length = int(
            rng.integers(
                5,
                30
            )
        )

        intensity = int(
            rng.integers(
                50,
                150
            )
        )

        cv2.line(
            image,
            (x, y),
            (
                min(
                    x + length,
                    width - 1
                ),
                y
            ),
            intensity,
            1
        )

    # ========================================================
    # SMALL BLUR
    # ========================================================

    if rng.random() < 0.4:

        image = cv2.GaussianBlur(
            image,
            (3, 3),
            0
        )

    # ========================================================
    # BRIGHTNESS / CONTRAST
    # ========================================================

    alpha = rng.uniform(
        0.85,
        1.15
    )

    beta = rng.uniform(
        -10,
        10
    )

    image = cv2.convertScaleAbs(
        image,
        alpha=alpha,
        beta=beta
    )

    # ========================================================
    # FINAL NORMALIZATION
    # ========================================================

    image = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return image.astype(
        np.uint8
    )


# ============================================================
# GENERATE HYBRID DATASET
# ============================================================

def generate_hybrid_dataset(
    output_directory,
    number_of_images=5000,
    starting_seed=100000
):

    output_directory = Path(
        output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 60)
    print("HYBRID DRAM + FINFET DATASET GENERATOR")
    print("=" * 60)

    print(
        f"Images : {number_of_images}"
    )

    print(
        "Size   : 1000 x 1000"
    )

    print(
        "Type   : Grayscale"
    )

    print(
        f"Output : {output_directory}"
    )

    print("=" * 60)
    print()

    for index in range(
        1,
        number_of_images + 1
    ):

        seed = (
            starting_seed + index
        )

        image = generate_hybrid_image(
            width=IMAGE_WIDTH,
            height=IMAGE_HEIGHT,
            seed=seed
        )

        filename = (
            f"hybrid_{index:05d}.png"
        )

        output_path = (
            output_directory / filename
        )

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:

            raise RuntimeError(
                f"Failed to save: {output_path}"
            )

        if (
            index == 1
            or index % 100 == 0
            or index == number_of_images
        ):

            print(
                f"[{index:5d}/{number_of_images}] "
                f"Generated {filename}"
            )

    print()
    print("=" * 60)
    print("HYBRID DATASET GENERATION COMPLETED")
    print("=" * 60)

    print(
        f"Total images : {number_of_images}"
    )

    print(
        f"Saved to     : {output_directory}"
    )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    # --------------------------------------------------------
    # HYBRID OUTPUT
    # --------------------------------------------------------

    output_directory = (
        project_root
        / "data"
        / "train"
        / "reference"
        / "hybrid"
    )

    generate_hybrid_dataset(
        output_directory=output_directory,
        number_of_images=NUMBER_OF_IMAGES,
        starting_seed=STARTING_SEED
    )