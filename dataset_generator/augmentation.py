import numpy as np
import cv2
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 1000


# ============================================================
# RANDOM ROTATION
# ============================================================

def random_rotation(image, rng):
    """
    Apply a small random rotation.
    """

    angle = rng.uniform(
        -5.0,
        5.0
    )

    height, width = image.shape[:2]

    center = (
        width // 2,
        height // 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REFLECT
    )

    return rotated


# ============================================================
# RANDOM FLIP
# ============================================================

def random_flip(image, rng):
    """
    Random horizontal / vertical flip.
    """

    probability = rng.random()

    if probability < 0.33:

        return cv2.flip(
            image,
            1
        )

    elif probability < 0.66:

        return cv2.flip(
            image,
            0
        )

    else:

        return image


# ============================================================
# RANDOM SCALE
# ============================================================

def random_scale(image, rng):
    """
    Slight zoom-in / zoom-out while maintaining
    the original image size.
    """

    height, width = image.shape[:2]

    scale = rng.uniform(
        0.95,
        1.05
    )

    new_width = int(
        width * scale
    )

    new_height = int(
        height * scale
    )

    resized = cv2.resize(
        image,
        (
            new_width,
            new_height
        ),
        interpolation=cv2.INTER_LINEAR
    )

    if scale >= 1.0:

        # Crop center
        start_x = (
            new_width - width
        ) // 2

        start_y = (
            new_height - height
        ) // 2

        result = resized[
            start_y:start_y + height,
            start_x:start_x + width
        ]

    else:

        # Pad
        result = cv2.copyMakeBorder(
            resized,
            0,
            height - new_height,
            0,
            width - new_width,
            cv2.BORDER_REFLECT
        )

        result = result[
            :height,
            :width
        ]

    return result


# ============================================================
# RANDOM BLUR
# ============================================================

def random_blur(image, rng):
    """
    Apply mild random blur.
    """

    probability = rng.random()

    if probability < 0.35:

        return cv2.GaussianBlur(
            image,
            (3, 3),
            0.5
        )

    elif probability < 0.50:

        return cv2.GaussianBlur(
            image,
            (5, 5),
            0.8
        )

    return image


# ============================================================
# RANDOM CONTRAST
# ============================================================

def random_contrast(image, rng):
    """
    Random contrast adjustment.
    """

    alpha = rng.uniform(
        0.85,
        1.15
    )

    beta = rng.uniform(
        -10,
        10
    )

    result = cv2.convertScaleAbs(
        image,
        alpha=alpha,
        beta=beta
    )

    return result


# ============================================================
# RANDOM GAUSSIAN NOISE
# ============================================================

def random_noise(image, rng):
    """
    Add small random Gaussian noise.
    """

    sigma = rng.uniform(
        1.0,
        5.0
    )

    noise = rng.normal(
        0,
        sigma,
        image.shape
    )

    noisy = (
        image.astype(
            np.float32
        )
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
# RANDOM BRIGHTNESS
# ============================================================

def random_brightness(image, rng):
    """
    Apply random brightness variation.
    """

    brightness = rng.uniform(
        -12,
        12
    )

    result = image.astype(
        np.float32
    )

    result += brightness

    result = np.clip(
        result,
        0,
        255
    )

    return result.astype(
        np.uint8
    )


# ============================================================
# LOCAL INTENSITY VARIATION
# ============================================================

def local_intensity_variation(
    image,
    rng
):
    """
    Simulate slow spatial illumination/intensity
    variation.
    """

    height, width = image.shape[:2]

    small_height = max(
        8,
        height // 50
    )

    small_width = max(
        8,
        width // 50
    )

    field = rng.normal(
        0,
        1,
        (
            small_height,
            small_width
        )
    ).astype(
        np.float32
    )

    field = cv2.resize(
        field,
        (
            width,
            height
        ),
        interpolation=cv2.INTER_CUBIC
    )

    field -= field.mean()

    std = field.std()

    if std > 0:

        field /= std

    strength = rng.uniform(
        1.5,
        5.0
    )

    result = (
        image.astype(
            np.float32
        )
        + field * strength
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
# RANDOM SHARPENING
# ============================================================

def random_sharpen(image, rng):
    """
    Apply mild sharpening.
    """

    if rng.random() < 0.30:

        blurred = cv2.GaussianBlur(
            image,
            (3, 3),
            0
        )

        sharpened = cv2.addWeighted(
            image,
            1.25,
            blurred,
            -0.25,
            0
        )

        return np.clip(
            sharpened,
            0,
            255
        ).astype(
            np.uint8
        )

    return image


# ============================================================
# COMPLETE AUGMENTATION PIPELINE
# ============================================================

def augment_image(
    image,
    seed=None
):
    """
    Apply a randomized augmentation pipeline.

    Pipeline:

        Input image
             ↓
        Rotation
             ↓
        Flip
             ↓
        Scale
             ↓
        Blur
             ↓
        Contrast
             ↓
        Brightness
             ↓
        Noise
             ↓
        Local intensity variation
             ↓
        Sharpening
             ↓
        Output
    """

    rng = np.random.default_rng(
        seed
    )

    # Make sure grayscale
    if len(image.shape) == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    image = image.astype(
        np.uint8
    )

    # 1. Rotation
    image = random_rotation(
        image,
        rng
    )

    # 2. Flip
    image = random_flip(
        image,
        rng
    )

    # 3. Scale
    image = random_scale(
        image,
        rng
    )

    # 4. Blur
    image = random_blur(
        image,
        rng
    )

    # 5. Contrast
    image = random_contrast(
        image,
        rng
    )

    # 6. Brightness
    image = random_brightness(
        image,
        rng
    )

    # 7. Noise
    image = random_noise(
        image,
        rng
    )

    # 8. Local intensity
    image = local_intensity_variation(
        image,
        rng
    )

    # 9. Sharpening
    image = random_sharpen(
        image,
        rng
    )

    # Final normalization
    image = np.clip(
        image,
        0,
        255
    ).astype(
        np.uint8
    )

    return image


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(
    input_path,
    output_path,
    seed=None
):
    """
    Read one image, augment it and save the result.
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

    augmented = augment_image(
        image,
        seed=seed
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        augmented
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

    # Test using one DRAM image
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
        / "dram_00001_augmented.png"
    )

    if input_file.exists():

        process_image(
            input_path=input_file,
            output_path=output_file,
            seed=54321
        )

        print()
        print(
            "Augmentation test completed!"
        )

    else:

        print(
            "Input image not found:"
        )

        print(
            input_file
        )