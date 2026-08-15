import csv
from pathlib import Path

import cv2

from wide_search_generator import create_wide_search


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 1000

NUMBER_OF_IMAGES = 5000

STARTING_SEED = 300000


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(image, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:

        raise RuntimeError(
            f"Failed to save image: {output_path}"
        )


# ============================================================
# GENERATE DATASET FOR ONE ARCHITECTURE
# ============================================================

def generate_architecture_dataset(
    reference_directory,
    search_directory,
    architecture,
    csv_writer,
    number_of_images=5000,
    starting_seed=300000
):
    """
    Generate search images and ground-truth labels
    from reference images.
    """

    reference_directory = Path(
        reference_directory
    )

    search_directory = Path(
        search_directory
    )

    search_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 60)
    print(
        f"{architecture.upper()} DATASET"
    )
    print("=" * 60)

    for index in range(
        1,
        number_of_images + 1
    ):

        # ----------------------------------------------------
        # Reference filename
        # ----------------------------------------------------

        reference_filename = (
            f"{architecture.lower()}_{index:05d}.png"
        )

        reference_path = (
            reference_directory
            / reference_filename
        )

        # ----------------------------------------------------
        # Check reference
        # ----------------------------------------------------

        if not reference_path.exists():

            print(
                f"WARNING: Missing reference: "
                f"{reference_filename}"
            )

            continue

        # ----------------------------------------------------
        # Read reference
        # ----------------------------------------------------

        reference = cv2.imread(
            str(reference_path),
            cv2.IMREAD_GRAYSCALE
        )

        if reference is None:

            print(
                f"WARNING: Could not read: "
                f"{reference_filename}"
            )

            continue

        # ----------------------------------------------------
        # Generate wide search
        # ----------------------------------------------------

        seed = (
            starting_seed
            + index
        )

        search_image, ground_truth = (
            create_wide_search(
                reference,
                seed=seed
            )
        )

        # ----------------------------------------------------
        # Search filename
        # ----------------------------------------------------

        search_filename = (
            f"{architecture.lower()}_search_{index:05d}.png"
        )

        search_path = (
            search_directory
            / search_filename
        )

        # ----------------------------------------------------
        # Save search image
        # ----------------------------------------------------

        save_image(
            search_image,
            search_path
        )

        # ----------------------------------------------------
        # Ground-truth record
        # ----------------------------------------------------

        image_id = (
            f"{architecture.lower()}_{index:05d}"
        )

        csv_writer.writerow(
            {
                "image_id": image_id,
                "architecture": architecture,
                "reference_image": reference_filename,
                "search_image": search_filename,
                "x": round(
                    ground_truth["x"],
                    2
                ),
                "y": round(
                    ground_truth["y"],
                    2
                ),
                "top_left_x": (
                    ground_truth["top_left_x"]
                ),
                "top_left_y": (
                    ground_truth["top_left_y"]
                ),
                "target_width": (
                    ground_truth["target_width"]
                ),
                "target_height": (
                    ground_truth["target_height"]
                )
            }
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            index == 1
            or index % 100 == 0
            or index == number_of_images
        ):

            print(
                f"[{index:5d}/{number_of_images}] "
                f"{search_filename} "
                f"X={ground_truth['x']:.2f} "
                f"Y={ground_truth['y']:.2f}"
            )


# ============================================================
# MAIN DATASET GENERATION
# ============================================================

def main():

    # --------------------------------------------------------
    # Project root
    # --------------------------------------------------------

    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    data_directory = (
        project_root
        / "data"
        / "train"
    )

    reference_directory = (
        data_directory
        / "reference"
    )

    search_directory = (
        data_directory
        / "search"
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    dram_reference = (
        reference_directory
        / "dram"
    )

    finfet_reference = (
        reference_directory
        / "finfet"
    )

    hybrid_reference = (
        reference_directory
        / "hybrid"
    )

    dram_search = (
        search_directory
        / "dram"
    )

    finfet_search = (
        search_directory
        / "finfet"
    )

    hybrid_search = (
        search_directory
        / "hybrid"
    )

    for directory in [
        dram_search,
        finfet_search,
        hybrid_search
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    labels_path = (
        data_directory
        / "labels.csv"
    )

    fieldnames = [
        "image_id",
        "architecture",
        "reference_image",
        "search_image",
        "x",
        "y",
        "top_left_x",
        "top_left_y",
        "target_width",
        "target_height"
    ]

    # --------------------------------------------------------
    # Open labels.csv
    # --------------------------------------------------------

    with open(
        labels_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # ====================================================
        # DRAM
        # ====================================================

        generate_architecture_dataset(
            reference_directory=dram_reference,
            search_directory=dram_search,
            architecture="DRAM",
            csv_writer=writer,
            number_of_images=NUMBER_OF_IMAGES,
            starting_seed=STARTING_SEED
        )

        # ====================================================
        # FINFET
        # ====================================================

        generate_architecture_dataset(
            reference_directory=finfet_reference,
            search_directory=finfet_search,
            architecture="FinFET",
            csv_writer=writer,
            number_of_images=NUMBER_OF_IMAGES,
            starting_seed=STARTING_SEED + 10000
        )

        # ====================================================
        # HYBRID
        # ====================================================

        generate_architecture_dataset(
            reference_directory=hybrid_reference,
            search_directory=hybrid_search,
            architecture="Hybrid",
            csv_writer=writer,
            number_of_images=NUMBER_OF_IMAGES,
            starting_seed=STARTING_SEED + 20000
        )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("FULL DATASET GENERATION COMPLETED")
    print("=" * 60)

    print(
        f"DRAM   : {NUMBER_OF_IMAGES}"
    )

    print(
        f"FinFET : {NUMBER_OF_IMAGES}"
    )

    print(
        f"Hybrid : {NUMBER_OF_IMAGES}"
    )

    print(
        f"Total  : "
        f"{NUMBER_OF_IMAGES * 3}"
    )

    print(
        f"Labels : {labels_path}"
    )

    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()