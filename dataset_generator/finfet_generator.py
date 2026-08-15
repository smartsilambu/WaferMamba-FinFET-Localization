"""
WaferMamba
FinFET Synthetic Reference + Search Image Generator

Output:
    data/
    └── finfet/
        ├── reference/
        │   └── finfet_reference.png
        ├── search/
        │   └── finfet_search.png
        └── labels.csv

Method:
    1. Create one continuous 10000 x 10000 physical layout
    2. Extract 1000 x 1000 reference image
    3. Downsample the SAME physical layout to 1000 x 1000 search image
    4. Therefore reference : search physical scale = 10 : 1
    5. Reference occupies approximately 100 x 100 pixels in search
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import csv
import shutil

import numpy as np
from PIL import Image, ImageFilter


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 17

# ============================================================
# ADDED: 5000 DATASET CONFIGURATION
# ============================================================

NUM_DATA = 5000

# Reference image
REF_SIZE = 1000

# Search image
SEARCH_SIZE = 1000

# Physical scale
SCALE = 10

# Full physical layout
LAYOUT_SIZE = REF_SIZE * SCALE

# Output names
REFERENCE_NAME = "finfet_reference.png"
SEARCH_NAME = "finfet_search.png"

# Reference crop position inside physical layout
# 4300 / 10 = 430 pixels in search
REF_X = 4300
REF_Y = 4300

# Output directory
PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "finfet"
)

REFERENCE_DIR = (
    OUTPUT_DIR
    / "reference"
)

SEARCH_DIR = (
    OUTPUT_DIR
    / "search"
)

LABEL_FILE = (
    OUTPUT_DIR
    / "labels.csv"
)

# Random generator
rng = np.random.default_rng(SEED)


# ============================================================
# SAFE RECTANGLE
# ============================================================

def safe_rectangle(
    img,
    x0,
    y0,
    x1,
    y1,
    value
):
    """
    Draw rectangle safely inside image boundaries.
    """

    # Convert to integers
    x0 = int(x0)
    y0 = int(y0)
    x1 = int(x1)
    y1 = int(y1)

    # Clip to image
    x0 = max(
        0,
        min(
            img.shape[1],
            x0
        )
    )

    x1 = max(
        0,
        min(
            img.shape[1],
            x1
        )
    )

    y0 = max(
        0,
        min(
            img.shape[0],
            y0
        )
    )

    y1 = max(
        0,
        min(
            img.shape[0],
            y1
        )
    )

    # Important safety check
    if x0 >= x1:
        return

    if y0 >= y1:
        return

    img[
        y0:y1,
        x0:x1
    ] = value


# ============================================================
# SAFE CIRCLE
# ============================================================

def draw_circle(
    img,
    cx,
    cy,
    radius,
    value
):
    """
    Draw a circle safely.
    """

    if radius <= 0:
        return

    # Bounding box
    x0 = max(
        0,
        int(cx - radius)
    )

    x1 = min(
        img.shape[1],
        int(cx + radius + 1)
    )

    y0 = max(
        0,
        int(cy - radius)
    )

    y1 = min(
        img.shape[0],
        int(cy + radius + 1)
    )

    # Safety check
    if x0 >= x1:
        return

    if y0 >= y1:
        return

    # Local grid
    yy, xx = np.ogrid[
        y0:y1,
        x0:x1
    ]

    mask = (
        (xx - cx) ** 2
        +
        (yy - cy) ** 2
        <= radius ** 2
    )

    patch = img[
        y0:y1,
        x0:x1
    ]

    patch[mask] = value

    img[
        y0:y1,
        x0:x1
    ] = patch


# ============================================================
# SAFE ROTATED ELLIPSE
# ============================================================

def draw_ellipse(
    img,
    cx,
    cy,
    length,
    width,
    angle,
    value
):
    """
    Draw a rotated ellipse.

    Includes boundary checks to prevent:
        ValueError:
        negative dimensions are not allowed
    """

    # --------------------------------------------------------
    # Parameter validation
    # --------------------------------------------------------

    if length <= 0:
        return

    if width <= 0:
        return

    # --------------------------------------------------------
    # Bounding radius
    # --------------------------------------------------------

    radius = int(
        max(
            length,
            width
        )
        *
        0.75
    )

    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    x0 = int(
        cx - radius
    )

    x1 = int(
        cx + radius + 1
    )

    y0 = int(
        cy - radius
    )

    y1 = int(
        cy + radius + 1
    )

    # --------------------------------------------------------
    # Clip
    # --------------------------------------------------------

    x0 = max(
        0,
        x0
    )

    y0 = max(
        0,
        y0
    )

    x1 = min(
        img.shape[1],
        x1
    )

    y1 = min(
        img.shape[0],
        y1
    )

    # --------------------------------------------------------
    # CRITICAL FIX
    # --------------------------------------------------------

    if x0 >= x1:
        return

    if y0 >= y1:
        return

    # --------------------------------------------------------
    # Local coordinate grid
    # --------------------------------------------------------

    yy, xx = np.mgrid[
        y0:y1,
        x0:x1
    ]

    # --------------------------------------------------------
    # Rotation
    # --------------------------------------------------------

    theta = np.deg2rad(
        angle
    )

    dx = (
        xx.astype(
            np.float32
        )
        -
        float(cx)
    )

    dy = (
        yy.astype(
            np.float32
        )
        -
        float(cy)
    )

    cos_theta = np.cos(
        theta
    )

    sin_theta = np.sin(
        theta
    )

    xr = (
        dx * cos_theta
        +
        dy * sin_theta
    )

    yr = (
        -dx * sin_theta
        +
        dy * cos_theta
    )

    # --------------------------------------------------------
    # Ellipse equation
    # --------------------------------------------------------

    ellipse = (
        (xr / (length / 2.0)) ** 2
        +
        (yr / (width / 2.0)) ** 2
    )

    mask = (
        ellipse <= 1.0
    )

    # --------------------------------------------------------
    # Apply
    # --------------------------------------------------------

    patch = img[
        y0:y1,
        x0:x1
    ]

    patch[mask] = value

    img[
        y0:y1,
        x0:x1
    ] = patch


# ============================================================
# ROTATED LINE
# ============================================================

def draw_rotated_line(
    img,
    cx,
    cy,
    length,
    width,
    angle,
    value
):
    """
    Draw a rotated line using small circles.
    """

    if length <= 0:
        return

    if width <= 0:
        return

    theta = np.deg2rad(
        angle
    )

    dx = (
        np.cos(theta)
        *
        length
        /
        2.0
    )

    dy = (
        np.sin(theta)
        *
        length
        /
        2.0
    )

    x_start = (
        cx - dx
    )

    y_start = (
        cy - dy
    )

    x_end = (
        cx + dx
    )

    y_end = (
        cy + dy
    )

    steps = max(
        2,
        int(length / 8)
    )

    radius = max(
        1,
        int(width / 2)
    )

    for t in np.linspace(
        0.0,
        1.0,
        steps
    ):

        x = (
            x_start
            +
            (
                x_end
                -
                x_start
            )
            * t
        )

        y = (
            y_start
            +
            (
                y_end
                -
                y_start
            )
            * t
        )

        draw_circle(
            img,
            int(x),
            int(y),
            radius,
            value
        )


# ============================================================
# CREATE CONTINUOUS FINFET LAYOUT
# ============================================================

def create_finfet_layout(
    size
):
    """
    Creates one continuous physical FinFET layout.

    IMPORTANT:
    This is the source from which BOTH:
        reference
        search

    are generated.
    """

    print(
        "Initializing physical layout..."
    )

    # --------------------------------------------------------
    # Base wafer / substrate
    # --------------------------------------------------------

    img = np.full(
        (
            size,
            size
        ),
        72,
        dtype=np.uint8
    )

    # --------------------------------------------------------
    # FinFET geometry
    # --------------------------------------------------------

    pitch_x = 185
    pitch_y = 205

    feature_angle = -24.0

    # ========================================================
    # FINFET REPEATED STRUCTURES
    # ========================================================

    total_rows = (
        size // pitch_y
        + 10
    )

    total_cols = (
        size // pitch_x
        + 10
    )

    print(
        f"Generating "
        f"{total_rows} x "
        f"{total_cols} FinFET cells..."
    )

    for row in range(
        -5,
        total_rows
    ):

        cy = (
            85
            +
            row * pitch_y
        )

        for col in range(
            -5,
            total_cols
        ):

            cx = (
                70
                +
                col * pitch_x
                +
                (
                    (row % 2)
                    * 8
                )
            )

            # ------------------------------------------------
            # Main FinFET body
            # ------------------------------------------------

            draw_ellipse(
                img,
                cx,
                cy,
                length=145,
                width=52,
                angle=feature_angle,
                value=155
            )

            # ------------------------------------------------
            # Secondary structure
            # ------------------------------------------------

            theta = np.deg2rad(
                feature_angle
            )

            side_x = (
                cx
                -
                np.sin(theta)
                *
                12
            )

            side_y = (
                cy
                +
                np.cos(theta)
                *
                12
            )

            draw_ellipse(
                img,
                side_x,
                side_y,
                length=120,
                width=14,
                angle=feature_angle,
                value=122
            )

            # ------------------------------------------------
            # Contact
            # ------------------------------------------------

            contact_distance = 48

            contact_x = (
                cx
                +
                np.cos(theta)
                *
                contact_distance
            )

            contact_y = (
                cy
                +
                np.sin(theta)
                *
                contact_distance
            )

            draw_circle(
                img,
                int(contact_x),
                int(contact_y),
                radius=17,
                value=194
            )

    # ========================================================
    # DIAGONAL INTERCONNECT LAYER
    # ========================================================

    print(
        "Generating interconnect layer..."
    )

    line_spacing = 185

    for offset in range(
        -size,
        size * 2,
        line_spacing
    ):

        draw_rotated_line(
            img,
            cx=offset,
            cy=size / 2,
            length=size * 1.5,
            width=6,
            angle=-24,
            value=103
        )

    # ========================================================
    # SECOND THIN INTERCONNECT LAYER
    # ========================================================

    for offset in range(
        -size,
        size * 2,
        line_spacing
    ):

        draw_rotated_line(
            img,
            cx=offset + 70,
            cy=size / 2,
            length=size * 1.5,
            width=3,
            angle=-24,
            value=88
        )

    # ========================================================
    # CENTRAL CROSS / JUNCTION
    # ========================================================

    print(
        "Creating central junction..."
    )

    center_x = (
        size // 2
    )

    center_y = (
        size // 2
    )

    # --------------------------------------------------------
    # Vertical section
    # --------------------------------------------------------

    safe_rectangle(
        img,
        center_x - 62,
        center_y - 125,
        center_x + 62,
        center_y + 125,
        112
    )

    # --------------------------------------------------------
    # Horizontal section
    # --------------------------------------------------------

    safe_rectangle(
        img,
        center_x - 150,
        center_y - 62,
        center_x + 150,
        center_y + 62,
        112
    )

    # --------------------------------------------------------
    # Inner junction
    # --------------------------------------------------------

    safe_rectangle(
        img,
        center_x - 100,
        center_y - 35,
        center_x + 100,
        center_y + 35,
        128
    )

    # --------------------------------------------------------
    # Upper transition
    # --------------------------------------------------------

    safe_rectangle(
        img,
        center_x - 42,
        center_y - 170,
        center_x + 42,
        center_y - 125,
        88
    )

    # --------------------------------------------------------
    # Lower transition
    # --------------------------------------------------------

    safe_rectangle(
        img,
        center_x - 42,
        center_y + 125,
        center_x + 42,
        center_y + 170,
        88
    )

    # --------------------------------------------------------
    # Center contact
    # --------------------------------------------------------

    draw_circle(
        img,
        center_x,
        center_y,
        35,
        175
    )

    # ========================================================
    # SUBTLE PHYSICAL TEXTURE
    # ========================================================

    print(
        "Adding physical texture..."
    )

    # Low-frequency deterministic texture
    yy, xx = np.indices(
        (
            size,
            size
        )
    )

    texture_x = (
        1.5
        *
        np.sin(
            2
            *
            np.pi
            *
            xx
            /
            137.0
        )
    )

    texture_y = (
        1.2
        *
        np.sin(
            2
            *
            np.pi
            *
            yy
            /
            173.0
        )
    )

    texture = (
        texture_x
        +
        texture_y
    )

    result = (
        img.astype(
            np.float32
        )
        +
        texture
    )

    result = np.clip(
        result,
        0,
        255
    )

    return result.astype(
        np.uint8
    )


# ============================================================
# EDGE ENHANCEMENT
# ============================================================

def edge_brighten(
    img,
    strength
):
    """
    Simple SEM-like edge enhancement.
    """

    a = img.astype(
        np.float32
    )

    gx = np.zeros_like(
        a
    )

    gy = np.zeros_like(
        a
    )

    gx[:, 1:-1] = (
        a[:, 2:]
        -
        a[:, :-2]
    ) * 0.5

    gy[1:-1, :] = (
        a[2:, :]
        -
        a[:-2, :]
    ) * 0.5

    gradient = np.sqrt(
        gx * gx
        +
        gy * gy
    )

    max_gradient = (
        gradient.max()
    )

    if max_gradient > 0:

        gradient = (
            gradient
            /
            max_gradient
        )

    result = (
        a
        +
        gradient
        *
        55.0
        *
        strength
    )

    result = np.clip(
        result,
        0,
        255
    )

    return result.astype(
        np.uint8
    )


# ============================================================
# ADD CONTROLLED NOISE
# ============================================================

def add_noise(
    img,
    sigma
):
    """
    Adds small deterministic SEM-like sensor noise.
    """

    noise = rng.normal(
        0,
        sigma,
        img.shape
    )

    result = (
        img.astype(
            np.float32
        )
        +
        noise
    )

    result = np.clip(
        result,
        0,
        255
    )

    return result.astype(
        np.uint8
    )


# ============================================================
# CREATE SEARCH IMAGE
# ============================================================

def create_search_image(
    full_layout
):
    """
    Downsample 10000 x 10000 physical layout
    to 1000 x 1000 search image.

    This produces the 10x physical scale difference.
    """

    print(
        "Creating 1000 x 1000 search image..."
    )

    image = Image.fromarray(
        full_layout,
        mode="L"
    )

    search = image.resize(
        (
            SEARCH_SIZE,
            SEARCH_SIZE
        ),
        resample=Image.Resampling.LANCZOS
    )

    return np.asarray(
        search,
        dtype=np.uint8
    )


# ============================================================
# CREATE REFERENCE IMAGE
# ============================================================

def create_reference_image(
    full_layout
):
    """
    Extract 1000 x 1000 high-resolution reference.
    """

    print(
        "Extracting reference image..."
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if REF_X < 0:
        raise ValueError(
            "REF_X cannot be negative."
        )

    if REF_Y < 0:
        raise ValueError(
            "REF_Y cannot be negative."
        )

    if (
        REF_X + REF_SIZE
        >
        full_layout.shape[1]
    ):

        raise ValueError(
            "Reference X position is outside layout."
        )

    if (
        REF_Y + REF_SIZE
        >
        full_layout.shape[0]
    ):

        raise ValueError(
            "Reference Y position is outside layout."
        )

    reference = full_layout[
        REF_Y:
        REF_Y + REF_SIZE,

        REF_X:
        REF_X + REF_SIZE
    ].copy()

    return reference


# ============================================================
# ADDED: CREATE REFERENCE AT A DIFFERENT POSITION
# ============================================================

def create_reference_image_at_position(
    full_layout,
    ref_x,
    ref_y
):
    """
    Same original reference extraction logic, but the crop
    position is supplied for each dataset item.

    No geometry, scale, rotation, or image-processing logic
    from the original generator is changed.
    """

    ref_x = int(ref_x)
    ref_y = int(ref_y)

    if ref_x < 0 or ref_y < 0:
        raise ValueError(
            "Reference position cannot be negative."
        )

    if (
        ref_x + REF_SIZE
        >
        full_layout.shape[1]
    ):
        raise ValueError(
            "Reference X position is outside layout."
        )

    if (
        ref_y + REF_SIZE
        >
        full_layout.shape[0]
    ):
        raise ValueError(
            "Reference Y position is outside layout."
        )

    reference = full_layout[
        ref_y:
        ref_y + REF_SIZE,
        ref_x:
        ref_x + REF_SIZE
    ].copy()

    return reference


# ============================================================
# ADDED: SAVE LABEL FOR EACH DATA ITEM
# ============================================================

def save_label_for_position(
    writer,
    image_id,
    ref_x,
    ref_y,
    reference_name,
    search_name
):
    """
    Save the exact reference position and its corresponding
    position/size in the search image.
    """

    search_x = (
        ref_x
        /
        SCALE
    )

    search_y = (
        ref_y
        /
        SCALE
    )

    search_width = (
        REF_SIZE
        /
        SCALE
    )

    search_height = (
        REF_SIZE
        /
        SCALE
    )

    writer.writerow(
        [
            image_id,
            reference_name,
            search_name,
            ref_x,
            ref_y,
            round(
                search_x,
                2
            ),
            round(
                search_y,
                2
            ),
            round(
                search_width,
                2
            ),
            round(
                search_height,
                2
            )
        ]
    )

    return (
        search_x,
        search_y,
        search_width,
        search_height
    )


# ============================================================
# ADDED: 5000 DATASET MAIN
# ============================================================


# ============================================================
# ADDED: REMOVE THE ORIGINAL CENTRAL TARGET
# ============================================================

def remove_original_junction(
    full_layout
):
    """
    Remove the single built-in central + junction from the
    original physical layout.

    The rest of the original FinFET geometry is untouched.
    A clean FinFET patch from another location is copied over
    the junction so that the search image contains only the
    newly inserted reference target.
    """

    background = full_layout.copy()

    center_x = LAYOUT_SIZE // 2
    center_y = LAYOUT_SIZE // 2

    # Large enough to cover the complete original junction.
    half_w = 190
    half_h = 190

    x0 = center_x - half_w
    x1 = center_x + half_w
    y0 = center_y - half_h
    y1 = center_y + half_h

    # Use a clean periodic FinFET region.
    # The source area is far away from the central junction.
    source_x0 = x0 - 1110
    source_x1 = x1 - 1110
    source_y0 = y0 - 820
    source_y1 = y1 - 820

    source_x0 = max(0, source_x0)
    source_y0 = max(0, source_y0)
    source_x1 = min(background.shape[1], source_x1)
    source_y1 = min(background.shape[0], source_y1)

    clean_patch = background[
        source_y0:source_y1,
        source_x0:source_x1
    ].copy()

    expected_h = y1 - y0
    expected_w = x1 - x0

    if (
        clean_patch.shape[0] != expected_h
        or
        clean_patch.shape[1] != expected_w
    ):
        raise ValueError(
            "Could not create clean junction background patch."
        )

    background[
        y0:y1,
        x0:x1
    ] = clean_patch

    return background


# ============================================================
# ADDED: PLACE THE SAME REFERENCE AT A NEW POSITION
# ============================================================

def place_reference_in_search_layout(
    background,
    reference,
    target_x,
    target_y
):
    """
    Insert the SAME 1000 x 1000 physical reference crop
    into a new physical position.

    The reference itself is NOT changed.
    Only its physical location inside the search layout
    changes.
    """

    target_x = int(target_x)
    target_y = int(target_y)

    if target_x < 0:
        raise ValueError(
            "target_x cannot be negative."
        )

    if target_y < 0:
        raise ValueError(
            "target_y cannot be negative."
        )

    if (
        target_x + REF_SIZE
        >
        background.shape[1]
    ):
        raise ValueError(
            "Reference does not fit horizontally."
        )

    if (
        target_y + REF_SIZE
        >
        background.shape[0]
    ):
        raise ValueError(
            "Reference does not fit vertically."
        )

    result = background.copy()

    result[
        target_y:
        target_y + REF_SIZE,
        target_x:
        target_x + REF_SIZE
    ] = reference

    return result


def generate_5000_dataset():

    print()
    print("=" * 70)
    print(
        "FINFET DATASET - ONE REFERENCE + 5000 SEARCH IMAGES"
    )
    print("=" * 70)

    print()

    # --------------------------------------------------------
    # CLEAN OLD OUTPUT FIRST
    # This guarantees exactly:
    #   1 reference image + 5000 search images
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    REFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SEARCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # STEP 1
    # Create the ORIGINAL physical FinFET layout.
    # Nothing in the original geometry is changed.
    # --------------------------------------------------------

    print(
        "STEP 1:"
    )

    print(
        "Creating 10000 x 10000 physical FinFET layout..."
    )

    full_layout = (
        create_finfet_layout(
            LAYOUT_SIZE
        )
    )

    print(
        "Physical layout created."
    )

    # --------------------------------------------------------
    # STEP 2
    # Create ONE fixed reference image.
    # --------------------------------------------------------

    print()
    print(
        "STEP 2:"
    )

    print(
        "Creating ONE reference image..."
    )

    reference = (
        create_reference_image(
            full_layout
        )
    )

    # Apply the SAME original reference processing.
    reference_processed = edge_brighten(
        reference,
        strength=0.65
    )

    reference_processed = add_noise(
        reference_processed,
        sigma=3.0
    )

    reference_processed = np.asarray(
        Image.fromarray(
            reference_processed
        ).filter(
            ImageFilter.GaussianBlur(
                radius=0.15
            )
        )
    )

    # Save ONLY ONE reference image.
    reference_name = REFERENCE_NAME

    reference_path = (
        REFERENCE_DIR
        /
        reference_name
    )

    save_image(
        reference_processed,
        reference_path
    )

    print(
        f"Reference saved:"
    )

    print(
        f"  {reference_path}"
    )

    # --------------------------------------------------------
    # STEP 3
    # Make a search background WITHOUT the original
    # central + junction.
    #
    # Then the SAME reference is inserted at a new random
    # physical position for every search image.
    # --------------------------------------------------------

    print()
    print(
        "STEP 3:"
    )

    print(
        "Preparing search background..."
    )

    search_background = (
        remove_original_junction(
            full_layout
        )
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with open(
        LABEL_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "image_id",
                "reference_image",
                "search_image",
                "reference_physical_x",
                "reference_physical_y",
                "search_x",
                "search_y",
                "search_width",
                "search_height"
            ]
        )

        # ====================================================
        # 5000 SEARCH IMAGES
        # ====================================================

        # Pre-generate UNIQUE target positions so every search
        # image gets a different location.
        max_x = LAYOUT_SIZE - REF_SIZE
        max_y = LAYOUT_SIZE - REF_SIZE

        possible_positions = (max_x + 1) * (max_y + 1)
        if NUM_DATA > possible_positions:
            raise ValueError(
                "NUM_DATA is larger than the number of available positions."
            )

        position_rng = np.random.default_rng(SEED)
        selected_indices = position_rng.choice(
            possible_positions,
            size=NUM_DATA,
            replace=False
        )

        for image_id in range(
            1,
            NUM_DATA + 1
        ):

            # ------------------------------------------------
            # DIFFERENT UNIQUE POSITION for the SAME reference
            # ------------------------------------------------

            flat_index = int(
                selected_indices[image_id - 1]
            )

            target_x = flat_index % (max_x + 1)
            target_y = flat_index // (max_x + 1)

            # ------------------------------------------------
            # Put SAME reference at this new position.
            # ------------------------------------------------

            physical_search = (
                place_reference_in_search_layout(
                    search_background,
                    reference,
                    target_x,
                    target_y
                )
            )

            # ------------------------------------------------
            # Original search-image downsampling.
            # ------------------------------------------------

            search = (
                create_search_image(
                    physical_search
                )
            )

            # ------------------------------------------------
            # Original search SEM processing.
            # ------------------------------------------------

            search = edge_brighten(
                search,
                strength=0.30
            )

            search = add_noise(
                search,
                sigma=2.0
            )

            search = np.asarray(
                Image.fromarray(
                    search
                ).filter(
                    ImageFilter.GaussianBlur(
                        radius=0.10
                    )
                )
            )

            # ------------------------------------------------
            # Search filename
            # ------------------------------------------------

            search_name = (
                f"finfet_search_{image_id:05d}.png"
            )

            search_path = (
                SEARCH_DIR
                /
                search_name
            )

            save_image(
                search,
                search_path
            )

            # ------------------------------------------------
            # Reference crop location in search image
            #
            # 10x physical scale:
            # 1000 physical px -> 100 search px
            # ------------------------------------------------

            search_x = (
                target_x
                /
                SCALE
            )

            search_y = (
                target_y
                /
                SCALE
            )

            search_width = (
                REF_SIZE
                /
                SCALE
            )

            search_height = (
                REF_SIZE
                /
                SCALE
            )

            writer.writerow(
                [
                    image_id,
                    reference_name,
                    search_name,
                    target_x,
                    target_y,
                    round(
                        search_x,
                        2
                    ),
                    round(
                        search_y,
                        2
                    ),
                    round(
                        search_width,
                        2
                    ),
                    round(
                        search_height,
                        2
                    )
                ]
            )

            if (
                image_id == 1
                or
                image_id % 100 == 0
                or
                image_id == NUM_DATA
            ):

                print(
                    f"[{image_id:04d}/{NUM_DATA}] "
                    f"SEARCH_X={search_x:7.2f} "
                    f"SEARCH_Y={search_y:7.2f}"
                )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "FINFET DATASET COMPLETED"
    )
    print("=" * 70)

    print()

    print(
        "ONE reference image:"
    )

    print(
        f"  {reference_path}"
    )

    print()

    print(
        "5000 search images:"
    )

    print(
        f"  {SEARCH_DIR}"
    )

    print()

    print(
        "Labels:"
    )

    print(
        f"  {LABEL_FILE}"
    )

    print()

    print(
        "Reference images : 1"
    )

    print(
        "Search images    : 5000"
    )

    print(
        "Different target positions : YES"
    )

    print(
        "Different reference images : NO"
    )

    print(
        "Different angle/scale      : NO"
    )

    print()

    print("=" * 70)




# ============================================================
# SAVE LABEL
# ============================================================

def save_label():

    # --------------------------------------------------------
    # Physical reference position
    # --------------------------------------------------------

    search_x = (
        REF_X
        /
        SCALE
    )

    search_y = (
        REF_Y
        /
        SCALE
    )

    # --------------------------------------------------------
    # Reference size in search image
    # --------------------------------------------------------

    search_width = (
        REF_SIZE
        /
        SCALE
    )

    search_height = (
        REF_SIZE
        /
        SCALE
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with open(
        LABEL_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "reference_x",
                "reference_y",
                "search_x",
                "search_y",
                "search_width",
                "search_height"
            ]
        )

        writer.writerow(
            [
                REF_X,
                REF_Y,
                round(
                    search_x,
                    2
                ),
                round(
                    search_y,
                    2
                ),
                round(
                    search_width,
                    2
                ),
                round(
                    search_height,
                    2
                )
            ]
        )

    return (
        search_x,
        search_y,
        search_width,
        search_height
    )


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(
    array,
    path
):

    image = Image.fromarray(
        array,
        mode="L"
    )

    image.save(
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "FINFET DATASET GENERATOR"
    )
    print("=" * 70)

    print()

    # ========================================================
    # CREATE OUTPUT DIRECTORIES
    # ========================================================

    REFERENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SEARCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # STEP 1
    # ========================================================

    print(
        "STEP 1:"
    )

    print(
        "Creating 10000 x 10000 "
        "physical FinFET layout..."
    )

    full_layout = (
        create_finfet_layout(
            LAYOUT_SIZE
        )
    )

    print(
        "Physical layout created."
    )

    print()

    # ========================================================
    # STEP 2
    # ========================================================

    print(
        "STEP 2:"
    )

    reference = (
        create_reference_image(
            full_layout
        )
    )

    # ========================================================
    # STEP 3
    # ========================================================

    print(
        "STEP 3:"
    )

    search = (
        create_search_image(
            full_layout
        )
    )

    # ========================================================
    # STEP 4
    # ========================================================

    print(
        "STEP 4:"
    )

    print(
        "Applying SEM-style processing..."
    )

    reference = edge_brighten(
        reference,
        strength=0.65
    )

    search = edge_brighten(
        search,
        strength=0.30
    )

    # --------------------------------------------------------
    # Small deterministic noise
    # --------------------------------------------------------

    reference = add_noise(
        reference,
        sigma=3.0
    )

    search = add_noise(
        search,
        sigma=2.0
    )

    # --------------------------------------------------------
    # Very light blur
    # --------------------------------------------------------

    reference = np.asarray(
        Image.fromarray(
            reference
        ).filter(
            ImageFilter.GaussianBlur(
                radius=0.15
            )
        )
    )

    search = np.asarray(
        Image.fromarray(
            search
        ).filter(
            ImageFilter.GaussianBlur(
                radius=0.10
            )
        )
    )

    # ========================================================
    # STEP 5
    # ========================================================

    print(
        "STEP 5:"
    )

    reference_path = (
        REFERENCE_DIR
        /
        REFERENCE_NAME
    )

    search_path = (
        SEARCH_DIR
        /
        SEARCH_NAME
    )

    print(
        "Saving reference..."
    )

    save_image(
        reference,
        reference_path
    )

    print(
        "Saving search..."
    )

    save_image(
        search,
        search_path
    )

    # ========================================================
    # STEP 6
    # ========================================================

    print(
        "STEP 6:"
    )

    (
        search_x,
        search_y,
        search_width,
        search_height
    ) = save_label()

    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    print()
    print("=" * 70)
    print(
        "FINFET GENERATION COMPLETED"
    )
    print("=" * 70)

    print()

    print(
        "Reference images: 1 ONLY"
    )

    print(
        f"  {reference_path}"
    )

    print()

    print(
        "Search image:"
    )

    print(
        f"  {search_path}"
    )

    print()

    print(
        "Label file:"
    )

    print(
        f"  {LABEL_FILE}"
    )

    print()

    print(
        "Reference size:"
    )

    print(
        f"  {REF_SIZE} x {REF_SIZE}"
    )

    print()

    print(
        "Search size:"
    )

    print(
        f"  {SEARCH_SIZE} x {SEARCH_SIZE}"
    )

    print()

    print(
        "Physical layout:"
    )

    print(
        f"  {LAYOUT_SIZE} x {LAYOUT_SIZE}"
    )

    print()

    print(
        "Reference physical position:"
    )

    print(
        f"  X = {REF_X}"
    )

    print(
        f"  Y = {REF_Y}"
    )

    print()

    print(
        "Target position inside search:"
    )

    print(
        f"  X = {search_x:.2f}"
    )

    print(
        f"  Y = {search_y:.2f}"
    )

    print()

    print(
        "Target size inside search:"
    )

    print(
        f"  Width  = {search_width:.2f}"
    )

    print(
        f"  Height = {search_height:.2f}"
    )

    print()

    print(
        "Scale relationship:"
    )

    print(
        "  Reference = 1 nm/pixel"
    )

    print(
        "  Search    = 10 nm/pixel"
    )

    print()

    print(
        "Reference occupies approximately "
        "100 x 100 pixels in search."
    )

    print()

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    generate_5000_dataset()
