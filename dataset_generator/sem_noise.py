import numpy as np
import cv2
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 1000


# ============================================================
# EDGE BRIGHTENING
# ============================================================

def apply_edge_brightening(
    image,
    strength=0.35,
    blur_size=5
):
    """
    Simulate SEM-style edge brightening.

    Strong intensity is added around structure boundaries.
    """

    image_float = image.astype(
        np.float32
    )

    # Detect edges
    edges = cv2.Canny(
        image,
        50,
        150
    )

    # Smooth edge map
    if blur_size > 1:
        edges_float = cv2.GaussianBlur(
            edges.astype(np.float32),
            (blur_size, blur_size),
            0
        )
    else:
        edges_float = edges.astype(
            np.float32
        )

    # Normalize
    edges_float /= 255.0

    # Edge enhancement
    enhancement = (
        edges_float
        * 255.0
        * strength
    )

    image_float += enhancement

    image_float = np.clip(
        image_float,
        0,
        255
    )

    return image_float.astype(
        np.uint8
    )


# ============================================================
# GAUSSIAN ELECTRONIC NOISE
# ============================================================

def add_gaussian_noise(
    image,
    sigma=8.0,
    seed=None
):
    """
    Add Gaussian sensor/electronic noise.
    """

    rng = np.random.default_rng(
        seed
    )

    image_float = image.astype(
        np.float32
    )

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    )

    noisy = (
        image_float
        + noise
    )

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return noisy.astype(
        np.uint8
    )


# ============================================================
# POISSON / SHOT NOISE
# ============================================================

def add_poisson_noise(
    image,
    strength=25.0,
    seed=None
):
    """
    Simulate photon/electron counting noise
    using a Poisson process.
    """

    rng = np.random.default_rng(
        seed
    )

    image_float = (
        image.astype(
            np.float32
        )
        / 255.0
    )

    # Scale intensity for Poisson sampling
    scaled = (
        image_float
        * strength
    )

    poisson = rng.poisson(
        scaled
    ).astype(
        np.float32
    )

    noisy = (
        poisson
        / strength
        * 255.0
    )

    noisy = np.clip(
        noisy,
        0,
        255
    )

    return noisy.astype(
        np.uint8
    )


# ============================================================
# CHARGING / BRIGHTNESS VARIATION
# ============================================================

def add_charging_variation(
    image,
    strength=0.12,
    seed=None
):
    """
    Simulate slow spatial intensity variation
    caused by charging / local imaging conditions.
    """

    rng = np.random.default_rng(
        seed
    )

    height, width = image.shape

    # Low-resolution random field
    small_h = max(
        8,
        height // 50
    )

    small_w = max(
        8,
        width // 50
    )

    field = rng.normal(
        0,
        1,
        (small_h, small_w)
    ).astype(
        np.float32
    )

    # Upscale to image size
    field = cv2.resize(
        field,
        (width, height),
        interpolation=cv2.INTER_CUBIC
    )

    # Normalize field
    field -= field.mean()

    std = field.std()

    if std > 0:
        field /= std

    # Convert to intensity variation
    variation = (
        field
        * 255.0
        * strength
    )

    image_float = image.astype(
        np.float32
    )

    image_float += variation

    image_float = np.clip(
        image_float,
        0,
        255
    )

    return image_float.astype(
        np.uint8
    )


# ============================================================
# LOCAL CONTRAST VARIATION
# ============================================================

def add_intensity_variation(
    image,
    seed=None
):
    """
    Apply small random brightness and contrast changes.
    """

    rng = np.random.default_rng(
        seed
    )

    alpha = rng.uniform(
        0.90,
        1.10
    )

    beta = rng.uniform(
        -8,
        8
    )

    output = cv2.convertScaleAbs(
        image,
        alpha=alpha,
        beta=beta
    )

    return output


# ============================================================
# SEM BLUR
# ============================================================

def apply_sem_blur(
    image,
    seed=None
):
    """
    Simulate limited SEM imaging resolution.
    """

    rng = np.random.default_rng(
        seed
    )

    # Select mild blur
    choice = rng.integers(
        0,
        3
    )

    if choice == 0:

        return image

    elif choice == 1:

        return cv2.GaussianBlur(
            image,
            (3, 3),
            0.6
        )

    else:

        return cv2.GaussianBlur(
            image,
            (5, 5),
            0.8
        )


# ============================================================
# COMPLETE SEM SIMULATION
# ============================================================

def simulate_sem(
    image,
    seed=None
):
    """
    Convert a clean synthetic layout into
    a SEM-like grayscale image.

    Pipeline:

        Clean Layout
             ↓
        Edge Brightening
             ↓
        Poisson Noise
             ↓
        Gaussian Noise
             ↓
        Charging Variation
             ↓
        Intensity Variation
             ↓
        SEM Blur
    """

    rng = np.random.default_rng(
        seed
    )

    # --------------------------------------------------------
    # Make sure grayscale
    # --------------------------------------------------------

    if len(image.shape) == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    image = image.astype(
        np.uint8
    )

    # --------------------------------------------------------
    # 1. Edge brightening
    # --------------------------------------------------------

    edge_strength = rng.uniform(
        0.20,
        0.45
    )

    image = apply_edge_brightening(
        image,
        strength=edge_strength
    )

    # --------------------------------------------------------
    # 2. Poisson noise
    # --------------------------------------------------------

    poisson_strength = rng.uniform(
        20,
        40
    )

    image = add_poisson_noise(
        image,
        strength=poisson_strength,
        seed=int(rng.integers(0, 1_000_000))
    )

    # --------------------------------------------------------
    # 3. Gaussian noise
    # --------------------------------------------------------

    gaussian_sigma = rng.uniform(
        3,
        10
    )

    image = add_gaussian_noise(
        image,
        sigma=gaussian_sigma,
        seed=int(rng.integers(0, 1_000_000))
    )

    # --------------------------------------------------------
    # 4. Charging variation
    # --------------------------------------------------------

    charging_strength = rng.uniform(
        0.04,
        0.12
    )

    image = add_charging_variation(
        image,
        strength=charging_strength,
        seed=int(rng.integers(0, 1_000_000))
    )

    # --------------------------------------------------------
    # 5. Intensity variation
    # --------------------------------------------------------

    image = add_intensity_variation(
        image,
        seed=int(rng.integers(0, 1_000_000))
    )

    # --------------------------------------------------------
    # 6. SEM blur
    # --------------------------------------------------------

    image = apply_sem_blur(
        image,
        seed=int(rng.integers(0, 1_000_000))
    )

    # --------------------------------------------------------
    # Final normalization
    # --------------------------------------------------------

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
# PROCESS ONE IMAGE FILE
# ============================================================

def process_image(
    input_path,
    output_path,
    seed=None
):
    """
    Read one clean synthetic image,
    apply SEM simulation,
    and save the result.
    """

    input_path = Path(
        input_path
    )

    output_path = Path(
        output_path
    )

    image = cv2.imread(
        str(input_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise FileNotFoundError(
            f"Cannot read image: {input_path}"
        )

    sem_image = simulate_sem(
        image,
        seed=seed
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        sem_image
    )

    if not success:

        raise RuntimeError(
            f"Could not save: {output_path}"
        )

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    # --------------------------------------------------------
    # Test using first DRAM image
    # --------------------------------------------------------

    input_file = (
        project_root
        / "data"
        / "train"
        / "reference"
        / "dram"
        / "dram_00001.png"
    )

    output_file = (
        project_root
        / "data"
        / "train"
        / "reference"
        / "dram"
        / "dram_00001_sem.png"
    )

    if input_file.exists():

        process_image(
            input_path=input_file,
            output_path=output_file,
            seed=12345
        )

        print()
        print(
            "SEM simulation test completed!"
        )

    else:

        print(
            "Input image not found:"
        )

        print(
            input_file
        )