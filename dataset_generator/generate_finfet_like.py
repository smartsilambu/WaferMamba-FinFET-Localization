"""
WaferMamba - FinFET Synthetic Reference + Wide Search Generator

Generates:

1. Reference image
   1000 x 1000 pixels
   1 nm / pixel

2. Wide-search image
   1000 x 1000 pixels
   10 nm / pixel

Both images originate from the SAME continuous
10000 x 10000 physical layout.

Therefore:

Reference = high-resolution local pattern
Search    = same physical layout at 10x lower resolution

The reference pattern occupies approximately
100 x 100 pixels inside the wide-search image.
"""


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import csv


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 17

# Reference image size
REF_SIZE = 1000

# Search image size
IMAGE_SIZE = 1000

# 10x physical scale difference
SCALE = 10

# Full physical layout
LAYOUT_SIZE = REF_SIZE * SCALE

# Physical resolution
REFERENCE_NM_PER_PIXEL = 1.0
SEARCH_NM_PER_PIXEL = 10.0

# Output files
REFERENCE_FILE = "reference_finfet.png"
WIDE_FILE = "wide_search_finfet.png"

# Ground-truth file
LABEL_FILE = "finfet_label.csv"


# ============================================================
# RANDOM GENERATOR
# ============================================================

rng = np.random.default_rng(SEED)


# ============================================================
# ROTATED ELLIPSE MASK
# ============================================================

def rotated_ellipse_mask(
    shape,
    cx,
    cy,
    length,
    width,
    angle_deg
):

    h, w = shape

    radius = int(
        max(length, width) * 0.65
    )

    x0 = max(
        0,
        int(cx - radius)
    )

    x1 = min(
        w,
        int(cx + radius + 1)
    )

    y0 = max(
        0,
        int(cy - radius)
    )

    y1 = min(
        h,
        int(cy + radius + 1)
    )

    if (
        x0 >= x1
        or
        y0 >= y1
    ):

        return None, None

    yy, xx = np.mgrid[
        y0:y1,
        x0:x1
    ]

    theta = np.deg2rad(
        angle_deg
    )

    dx = xx - cx
    dy = yy - cy

    xr = (
        dx * np.cos(theta)
        +
        dy * np.sin(theta)
    )

    yr = (
        -dx * np.sin(theta)
        +
        dy * np.cos(theta)
    )

    mask = (
        (xr / (length / 2.0)) ** 2
        +
        (yr / (width / 2.0)) ** 2
        <= 1.0
    )

    return (
        (y0, y1, x0, x1),
        mask
    )


# ============================================================
# DRAW ROTATED FINFET FEATURE
# ============================================================

def draw_rotated_feature(
    img,
    cx,
    cy,
    length,
    width,
    angle,
    value
):

    result = rotated_ellipse_mask(
        img.shape,
        cx,
        cy,
        length,
        width,
        angle
    )

    if result[0] is None:
        return

    (
        y0,
        y1,
        x0,
        x1
    ), mask = result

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
# DRAW ROTATED LINE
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

    theta = np.deg2rad(
        angle
    )

    dx = (
        np.cos(theta)
        *
        length
        /
        2
    )

    dy = (
        np.sin(theta)
        *
        length
        /
        2
    )

    x1 = int(
        cx - dx
    )

    y1 = int(
        cy - dy
    )

    x2 = int(
        cx + dx
    )

    y2 = int(
        cy + dy
    )

    steps = max(
        abs(x2 - x1),
        abs(y2 - y1),
        1
    )

    xs = np.linspace(
        x1,
        x2,
        steps + 1
    ).astype(int)

    ys = np.linspace(
        y1,
        y2,
        steps + 1
    ).astype(int)

    radius = max(
        1,
        int(width / 2)
    )

    for x, y in zip(
        xs,
        ys
    ):

        yy0 = max(
            0,
            y - radius
        )

        yy1 = min(
            img.shape[0],
            y + radius + 1
        )

        xx0 = max(
            0,
            x - radius
        )

        xx1 = min(
            img.shape[1],
            x + radius + 1
        )

        if (
            yy0 >= yy1
            or
            xx0 >= xx1
        ):
            continue

        yy, xx = np.ogrid[
            yy0:yy1,
            xx0:xx1
        ]

        mask = (
            (xx - x) ** 2
            +
            (yy - y) ** 2
            <= radius ** 2
        )

        patch = img[
            yy0:yy1,
            xx0:xx1
        ]

        patch[mask] = value

        img[
            yy0:yy1,
            xx0:xx1
        ] = patch


# ============================================================
# DRAW CIRCULAR CONTACT
# ============================================================

def draw_circle(
    img,
    cx,
    cy,
    radius,
    value
):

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

    if (
        x0 >= x1
        or
        y0 >= y1
    ):
        return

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
# FINFET CONTINUOUS PHYSICAL LAYOUT
# ============================================================

def make_finfet_layout(size):

    """
    Creates ONE continuous physical layout.

    This is important:

        10000 x 10000 physical layout
                    |
          +---------+---------+
          |                   |
       reference           wide search
        crop                downsample
          |                   |
       1000x1000           1000x1000
        1 nm/px             10 nm/px

    The same physical structures therefore exist
    in both images.
    """

    img = np.full(
        (
            size,
            size
        ),
        72,
        dtype=np.uint8
    )

    # ========================================================
    # GLOBAL ORIENTATION
    # ========================================================

    feature_angle = -24.0

    trace_angle = -24.0

    # ========================================================
    # PERIODIC FIN PITCH
    # ========================================================

    pitch_x = 185

    pitch_y = 205

    phase_x = 70

    phase_y = 85

    # ========================================================
    # DIAGONAL INTERCONNECT LAYER
    # ========================================================

    for col in range(
        -8,
        int(
            np.ceil(
                size / pitch_x
            )
        ) + 8
    ):

        cx = (
            phase_x
            +
            col * pitch_x
        )

        draw_rotated_line(
            img,
            cx,
            size / 2,
            size * 1.35,
            7,
            trace_angle,
            105
        )

    # ========================================================
    # SECOND TRACE LAYER
    # ========================================================

    for col in range(
        -8,
        int(
            np.ceil(
                size / pitch_x
            )
        ) + 8
    ):

        cx = (
            phase_x
            +
            col * pitch_x
            +
            72
        )

        draw_rotated_line(
            img,
            cx,
            size / 2,
            size * 1.35,
            3,
            trace_angle,
            88
        )

    # ========================================================
    # REPEATED FINFET STRUCTURES
    # ========================================================

    for row in range(
        -8,
        int(
            np.ceil(
                size / pitch_y
            )
        ) + 8
    ):

        for col in range(
            -8,
            int(
                np.ceil(
                    size / pitch_x
                )
            ) + 8
        ):

            cx = (
                phase_x
                +
                col * pitch_x
                +
                (row % 2) * 8
            )

            cy = (
                phase_y
                +
                row * pitch_y
            )

            # ------------------------------------------------
            # Main elongated feature
            # ------------------------------------------------

            draw_rotated_feature(
                img,
                cx,
                cy,
                length=145,
                width=52,
                angle=feature_angle,
                value=155
            )

            # ------------------------------------------------
            # Dark side structure
            # ------------------------------------------------

            theta = np.deg2rad(
                feature_angle
            )

            side_x = (
                cx
                -
                np.sin(theta)
                * 10
            )

            side_y = (
                cy
                +
                np.cos(theta)
                * 10
            )

            draw_rotated_feature(
                img,
                side_x,
                side_y,
                length=122,
                width=15,
                angle=feature_angle,
                value=126
            )

            # ------------------------------------------------
            # Bright circular contact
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
                contact_x,
                contact_y,
                radius=17,
                value=194
            )

    # ========================================================
    # CENTRAL CROSS / JUNCTION
    # ========================================================

    center_x = size // 2

    center_y = size // 2

    cross_value = 112

    # --------------------------------------------------------
    # Vertical body
    # --------------------------------------------------------

    img[
        center_y - 125:
        center_y + 125,

        center_x - 62:
        center_x + 62
    ] = cross_value

    # --------------------------------------------------------
    # Horizontal body
    # --------------------------------------------------------

    img[
        center_y - 62:
        center_y + 62,

        center_x - 150:
        center_x + 150
    ] = cross_value

    # --------------------------------------------------------
    # Inner junction
    # --------------------------------------------------------

    img[
        center_y - 35:
        center_y + 35,

        center_x - 100:
        center_x + 100
    ] = 126

    # --------------------------------------------------------
    # Upper transition
    # --------------------------------------------------------

    img[
        center_y - 170:
        center_y - 125,

        center_x - 42:
        center_x + 42
    ] = 88

    # --------------------------------------------------------
    # Lower transition
    # --------------------------------------------------------

    img[
        center_y + 125:
        center_y + 170,

        center_x - 42:
        center_x + 42
    ] = 88

    # ========================================================
    # SUBTLE GLOBAL TEXTURE
    # ========================================================

    yy, xx = np.indices(
        (
            size,
            size
        )
    )

    texture = (
        2.0
        *
        np.sin(
            2
            *
            np.pi
            *
            xx
            /
            91.0
        )
        +
        1.5
        *
        np.sin(
            2
            *
            np.pi
            *
            yy
            /
            137.0
        )
    )

    textured = (
        img.astype(
            np.float32
        )
        +
        texture
    )

    return np.clip(
        textured,
        0,
        255
    ).astype(
        np.uint8
    )


# ============================================================
# EDGE BRIGHTENING
# ============================================================

def edge_brighten(
    img,
    strength
):

    a = img.astype(
        np.float32
    )

    gx = np.zeros_like(a)

    gy = np.zeros_like(a)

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

    grad = np.sqrt(
        gx * gx
        +
        gy * gy
    )

    if grad.max() > 0:

        grad /= grad.max()

    out = (
        a
        +
        grad
        *
        (
            70.0
            *
            strength
        )
    )

    return np.clip(
        out,
        0,
        255
    ).astype(
        np.uint8
    )


# ============================================================
# SENSOR NOISE
# ============================================================

def add_noise(
    img,
    sigma
):

    noise = rng.normal(
        0,
        sigma,
        img.shape
    )

    out = (
        img.astype(
            np.float32
        )
        +
        noise.astype(
            np.float32
        )
    )

    return np.clip(
        out,
        0,
        255
    ).astype(
        np.uint8
    )


# ============================================================
# SAVE LABEL
# ============================================================

def save_label(
    label_path,
    ref_x,
    ref_y
):

    target_x = (
        ref_x /
        SCALE
    )

    target_y = (
        ref_y /
        SCALE
    )

    target_w = (
        REF_SIZE /
        SCALE
    )

    target_h = (
        REF_SIZE /
        SCALE
    )

    with open(
        label_path,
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
                ref_x,
                ref_y,
                round(
                    target_x,
                    2
                ),
                round(
                    target_y,
                    2
                ),
                round(
                    target_w,
                    2
                ),
                round(
                    target_h,
                    2
                )
            ]
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "WaferMamba FinFET Synthetic Dataset Generator"
    )
    print("=" * 70)

    print()
    print(
        "Step 1 : Creating continuous physical layout..."
    )

    # ========================================================
    # CREATE ONE 10000 x 10000 LAYOUT
    # ========================================================

    full_layout = make_finfet_layout(
        LAYOUT_SIZE
    )

    print(
        f"Physical layout : "
        f"{LAYOUT_SIZE} x {LAYOUT_SIZE}"
    )

    # ========================================================
    # SELECT REFERENCE CROP
    # ========================================================

    max_offset = (
        LAYOUT_SIZE
        -
        REF_SIZE
    )

    center = (
        LAYOUT_SIZE //
        2
    )

    ref_x = int(
        np.clip(
            center
            -
            REF_SIZE // 2
            +
            rng.integers(
                -700,
                701
            ),
            0,
            max_offset
        )
    )

    ref_y = int(
        np.clip(
            center
            -
            REF_SIZE // 2
            +
            rng.integers(
                -700,
                701
            ),
            0,
            max_offset
        )
    )

    print()
    print(
        "Step 2 : Extracting reference crop..."
    )

    reference = full_layout[
        ref_y:
        ref_y + REF_SIZE,

        ref_x:
        ref_x + REF_SIZE
    ].copy()

    # ========================================================
    # CREATE WIDE SEARCH
    # ========================================================

    print(
        "Step 3 : Creating wide-search image..."
    )

    wide_image = Image.fromarray(
        full_layout,
        mode="L"
    )

    wide_image = wide_image.resize(
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        ),
        resample=Image.Resampling.LANCZOS
    )

    wide = np.asarray(
        wide_image,
        dtype=np.uint8
    )

    # ========================================================
    # SEM PROCESSING
    # ========================================================

    print(
        "Step 4 : Applying SEM processing..."
    )

    reference = edge_brighten(
        reference,
        strength=0.65
    )

    wide = edge_brighten(
        wide,
        strength=0.30
    )

    # ========================================================
    # ADD SMALL SENSOR NOISE
    # ========================================================

    reference = add_noise(
        reference,
        sigma=4.0
    )

    wide = add_noise(
        wide,
        sigma=2.8
    )

    # ========================================================
    # LIGHT BLUR
    # ========================================================

    reference = np.asarray(
        Image.fromarray(
            reference
        ).filter(
            ImageFilter.GaussianBlur(
                0.18
            )
        )
    )

    wide = np.asarray(
        Image.fromarray(
            wide
        ).filter(
            ImageFilter.GaussianBlur(
                0.12
            )
        )
    )

    # ========================================================
    # SAVE REFERENCE
    # ========================================================

    print(
        "Step 5 : Saving reference image..."
    )

    Image.fromarray(
        reference,
        mode="L"
    ).save(
        REFERENCE_FILE
    )

    # ========================================================
    # SAVE SEARCH
    # ========================================================

    print(
        "Step 6 : Saving wide-search image..."
    )

    Image.fromarray(
        wide,
        mode="L"
    ).save(
        WIDE_FILE
    )

    # ========================================================
    # SAVE LABEL
    # ========================================================

    print(
        "Step 7 : Saving ground-truth label..."
    )

    save_label(
        LABEL_FILE,
        ref_x,
        ref_y
    )

    # ========================================================
    # PRINT RESULT
    # ========================================================

    target_x = (
        ref_x /
        SCALE
    )

    target_y = (
        ref_y /
        SCALE
    )

    target_w = (
        REF_SIZE /
        SCALE
    )

    target_h = (
        REF_SIZE /
        SCALE
    )

    print()
    print("=" * 70)
    print(
        "GENERATION COMPLETED"
    )
    print("=" * 70)

    print()
    print(
        f"Reference image : "
        f"{REFERENCE_FILE}"
    )

    print(
        f"Search image    : "
        f"{WIDE_FILE}"
    )

    print(
        f"Label file      : "
        f"{LABEL_FILE}"
    )

    print()

    print(
        f"Reference size  : "
        f"{REF_SIZE} x {REF_SIZE}"
    )

    print(
        f"Search size     : "
        f"{IMAGE_SIZE} x {IMAGE_SIZE}"
    )

    print()

    print(
        f"Reference scale : "
        f"{REFERENCE_NM_PER_PIXEL} nm/pixel"
    )

    print(
        f"Search scale    : "
        f"{SEARCH_NM_PER_PIXEL} nm/pixel"
    )

    print()

    print(
        "Target inside search:"
    )

    print(
        f"X      : {target_x:.2f}"
    )

    print(
        f"Y      : {target_y:.2f}"
    )

    print(
        f"Width  : {target_w:.2f}"
    )

    print(
        f"Height : {target_h:.2f}"
    )

    print()

    print(
        "The reference pattern occupies "
        "approximately 100 x 100 pixels "
        "inside the search image."
    )

    print()

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()