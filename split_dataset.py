from pathlib import Path
import shutil
import csv
import random


# ============================================================
# FINFET DATASET SPLITTER
# 5000 -> 3500 TRAIN + 750 VALIDATION + 750 TEST
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 20260811

TRAIN_COUNT = 3500
VALIDATION_COUNT = 750
TEST_COUNT = 750

TOTAL_COUNT = (
    TRAIN_COUNT
    + VALIDATION_COUNT
    + TEST_COUNT
)


# ============================================================
# PROJECT PATH
# ============================================================

# split_dataset.py is directly inside:
# D:\WaferMamba_Project\
#
# Therefore .parent = D:\WaferMamba_Project

PROJECT_ROOT = (
    Path(__file__).resolve().parent
)


# ============================================================
# SOURCE DATASET
# ============================================================

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "finfet"
)

SOURCE_REFERENCE_DIR = (
    SOURCE_DIR
    / "reference"
)

SOURCE_SEARCH_DIR = (
    SOURCE_DIR
    / "search"
)

SOURCE_LABEL_FILE = (
    SOURCE_DIR
    / "labels.csv"
)


# ============================================================
# OUTPUT DATASETS
# ============================================================

TRAIN_DIR = (
    PROJECT_ROOT
    / "data"
    / "train"
)

VALIDATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "validation"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "test"
)


# ============================================================
# PRINT PATHS
# ============================================================

def print_paths():

    print()
    print("=" * 70)
    print("PROJECT PATHS")
    print("=" * 70)

    print()
    print(
        f"Project root : {PROJECT_ROOT}"
    )

    print(
        f"Source       : {SOURCE_DIR}"
    )

    print(
        f"Train        : {TRAIN_DIR}"
    )

    print(
        f"Validation   : {VALIDATION_DIR}"
    )

    print(
        f"Test         : {TEST_DIR}"
    )

    print()


# ============================================================
# CHECK SOURCE DATASET
# ============================================================

def check_source_dataset():

    print("=" * 70)
    print("CHECKING FINFET DATASET")
    print("=" * 70)

    print()

    # --------------------------------------------------------
    # Source folder
    # --------------------------------------------------------

    if not SOURCE_DIR.exists():

        raise FileNotFoundError(
            "\nSource dataset not found:\n"
            f"{SOURCE_DIR}\n\n"
            "Expected structure:\n"
            "data/\n"
            "└── finfet_5000/\n"
            "    ├── reference/\n"
            "    ├── search/\n"
            "    └── labels.csv\n"
        )


    # --------------------------------------------------------
    # Reference folder
    # --------------------------------------------------------

    if not SOURCE_REFERENCE_DIR.exists():

        raise FileNotFoundError(
            "\nReference folder not found:\n"
            f"{SOURCE_REFERENCE_DIR}"
        )


    # --------------------------------------------------------
    # Search folder
    # --------------------------------------------------------

    if not SOURCE_SEARCH_DIR.exists():

        raise FileNotFoundError(
            "\nSearch folder not found:\n"
            f"{SOURCE_SEARCH_DIR}"
        )


    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    if not SOURCE_LABEL_FILE.exists():

        raise FileNotFoundError(
            "\nlabels.csv not found:\n"
            f"{SOURCE_LABEL_FILE}"
        )


    # --------------------------------------------------------
    # Find PNG files
    # --------------------------------------------------------

    search_images = sorted(
        SOURCE_SEARCH_DIR.glob(
            "*.png"
        )
    )


    reference_images = sorted(
        SOURCE_REFERENCE_DIR.glob(
            "*.png"
        )
    )


    print(
        f"Reference images : "
        f"{len(reference_images)}"
    )

    print(
        f"Search images    : "
        f"{len(search_images)}"
    )

    print(
        f"Expected search  : "
        f"{TOTAL_COUNT}"
    )

    print()


    # --------------------------------------------------------
    # Validate reference
    # --------------------------------------------------------

    if len(reference_images) != 1:

        raise ValueError(
            "\nExpected exactly 1 reference image.\n"
            f"Found: {len(reference_images)}"
        )


    # --------------------------------------------------------
    # Validate search count
    # --------------------------------------------------------

    if len(search_images) != TOTAL_COUNT:

        raise ValueError(
            "\nIncorrect search image count.\n"
            f"Expected: {TOTAL_COUNT}\n"
            f"Found   : {len(search_images)}"
        )


    print(
        "SOURCE DATASET STATUS : OK"
    )

    print()

    return (
        reference_images[0],
        search_images
    )


# ============================================================
# READ LABELS
# ============================================================

def read_labels():

    print("=" * 70)
    print("READING LABELS")
    print("=" * 70)

    print()

    with open(
        SOURCE_LABEL_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(
            file
        )

        fieldnames = (
            reader.fieldnames
        )

        rows = list(
            reader
        )


    if fieldnames is None:

        raise ValueError(
            "labels.csv has no header."
        )


    print(
        f"Label rows : {len(rows)}"
    )

    print()


    if len(rows) != TOTAL_COUNT:

        raise ValueError(
            "\nIncorrect label count.\n"
            f"Expected: {TOTAL_COUNT}\n"
            f"Found   : {len(rows)}"
        )


    if "search_image" not in fieldnames:

        raise ValueError(
            "\nlabels.csv must contain "
            "'search_image' column."
        )


    # --------------------------------------------------------
    # Build dictionary
    # --------------------------------------------------------

    label_map = {}


    for row in rows:

        search_name = (
            row["search_image"]
        )


        if search_name in label_map:

            raise ValueError(
                f"\nDuplicate label found:\n"
                f"{search_name}"
            )


        label_map[
            search_name
        ] = row


    print(
        "LABEL STATUS : OK"
    )

    print()

    return (
        fieldnames,
        label_map
    )


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

def prepare_output_folder(
    split_dir
):

    # --------------------------------------------------------
    # Remove previous split
    # --------------------------------------------------------

    if split_dir.exists():

        print(
            f"Removing old folder:\n"
            f"{split_dir}"
        )

        shutil.rmtree(
            split_dir
        )


    # --------------------------------------------------------
    # Create folders
    # --------------------------------------------------------

    reference_dir = (
        split_dir
        / "reference"
    )

    search_dir = (
        split_dir
        / "search"
    )


    reference_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    search_dir.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# RANDOM SPLIT
# ============================================================

def create_random_split(
    search_images
):

    print("=" * 70)
    print("CREATING RANDOM SPLIT")
    print("=" * 70)

    print()

    images = list(
        search_images
    )


    # --------------------------------------------------------
    # Fixed random seed
    # --------------------------------------------------------

    random_generator = (
        random.Random(
            SEED
        )
    )


    random_generator.shuffle(
        images
    )


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    train_images = images[
        0:
        TRAIN_COUNT
    ]


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    validation_images = images[
        TRAIN_COUNT:
        TRAIN_COUNT + VALIDATION_COUNT
    ]


    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    test_images = images[
        TRAIN_COUNT + VALIDATION_COUNT:
        TOTAL_COUNT
    ]


    print(
        f"Train      : "
        f"{len(train_images)}"
    )

    print(
        f"Validation : "
        f"{len(validation_images)}"
    )

    print(
        f"Test       : "
        f"{len(test_images)}"
    )

    print()


    # --------------------------------------------------------
    # Final check
    # --------------------------------------------------------

    total = (
        len(train_images)
        +
        len(validation_images)
        +
        len(test_images)
    )


    if total != TOTAL_COUNT:

        raise RuntimeError(
            "Split count does not equal 5000."
        )


    return (
        train_images,
        validation_images,
        test_images
    )


# ============================================================
# COPY REFERENCE
# ============================================================

def copy_reference(
    reference_path,
    split_dir
):

    destination = (
        split_dir
        / "reference"
        / reference_path.name
    )


    shutil.copy2(
        reference_path,
        destination
    )


# ============================================================
# COPY SEARCH IMAGES
# ============================================================

def copy_search_images(
    images,
    split_dir
):

    destination_dir = (
        split_dir
        / "search"
    )


    total = len(
        images
    )


    for index, image_path in enumerate(
        images,
        start=1
    ):

        destination = (
            destination_dir
            / image_path.name
        )


        shutil.copy2(
            image_path,
            destination
        )


        if (
            index == 1
            or
            index % 500 == 0
            or
            index == total
        ):

            print(
                f"    Copied "
                f"{index}/{total}"
            )


# ============================================================
# WRITE LABELS
# ============================================================

def write_labels(
    images,
    label_map,
    fieldnames,
    split_dir
):

    output_file = (
        split_dir
        / "labels.csv"
    )


    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )


        writer.writeheader()


        for image_path in images:

            image_name = (
                image_path.name
            )


            if image_name not in label_map:

                raise ValueError(
                    f"No label found for:\n"
                    f"{image_name}"
                )


            writer.writerow(
                label_map[
                    image_name
                ]
            )


    print(
        f"    Labels saved:"
    )

    print(
        f"    {output_file}"
    )


# ============================================================
# CREATE ONE SPLIT
# ============================================================

def create_split(
    split_name,
    images,
    split_dir,
    reference_path,
    label_map,
    fieldnames
):

    print()
    print("=" * 70)
    print(
        f"CREATING {split_name.upper()}"
    )
    print("=" * 70)

    print()


    # --------------------------------------------------------
    # Prepare
    # --------------------------------------------------------

    prepare_output_folder(
        split_dir
    )


    # --------------------------------------------------------
    # Reference
    # --------------------------------------------------------

    print(
        "Copying reference..."
    )

    copy_reference(
        reference_path,
        split_dir
    )


    # --------------------------------------------------------
    # Search
    # --------------------------------------------------------

    print(
        "Copying search images..."
    )

    copy_search_images(
        images,
        split_dir
    )


    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    print(
        "Creating labels.csv..."
    )

    write_labels(
        images,
        label_map,
        fieldnames,
        split_dir
    )


    print()

    print(
        f"{split_name.upper()} CREATED SUCCESSFULLY"
    )


# ============================================================
# VERIFY ONE SPLIT
# ============================================================

def verify_split(
    split_name,
    split_dir,
    expected_search_count
):

    reference_dir = (
        split_dir
        / "reference"
    )

    search_dir = (
        split_dir
        / "search"
    )

    labels_file = (
        split_dir
        / "labels.csv"
    )


    reference_count = len(
        list(
            reference_dir.glob(
                "*.png"
            )
        )
    )


    search_count = len(
        list(
            search_dir.glob(
                "*.png"
            )
        )
    )


    if not labels_file.exists():

        raise FileNotFoundError(
            f"{split_name}: labels.csv missing."
        )


    with open(
        labels_file,
        "r",
        encoding="utf-8"
    ) as file:

        lines = file.readlines()


    label_count = (
        len(lines) - 1
    )


    print()
    print(
        f"{split_name.upper()} VERIFICATION"
    )

    print(
        f"  Reference : "
        f"{reference_count}"
    )

    print(
        f"  Search    : "
        f"{search_count}"
    )

    print(
        f"  Labels    : "
        f"{label_count}"
    )


    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if reference_count != 1:

        raise RuntimeError(
            f"{split_name}: "
            f"reference count must be 1."
        )


    if search_count != expected_search_count:

        raise RuntimeError(
            f"{split_name}: "
            f"expected {expected_search_count} "
            f"search images, found "
            f"{search_count}."
        )


    if label_count != expected_search_count:

        raise RuntimeError(
            f"{split_name}: "
            f"expected {expected_search_count} "
            f"labels, found "
            f"{label_count}."
        )


    print(
        "  STATUS    : OK"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "FINFET DATASET SPLITTER"
    )
    print("=" * 70)


    # --------------------------------------------------------
    # Show paths
    # --------------------------------------------------------

    print_paths()


    # --------------------------------------------------------
    # Check source
    # --------------------------------------------------------

    (
        reference_path,
        search_images
    ) = check_source_dataset()


    # --------------------------------------------------------
    # Read labels
    # --------------------------------------------------------

    (
        fieldnames,
        label_map
    ) = read_labels()


    # --------------------------------------------------------
    # Create random split
    # --------------------------------------------------------

    (
        train_images,
        validation_images,
        test_images
    ) = create_random_split(
        search_images
    )


    # --------------------------------------------------------
    # Create TRAIN
    # --------------------------------------------------------

    create_split(
        "train",
        train_images,
        TRAIN_DIR,
        reference_path,
        label_map,
        fieldnames
    )


    # --------------------------------------------------------
    # Create VALIDATION
    # --------------------------------------------------------

    create_split(
        "validation",
        validation_images,
        VALIDATION_DIR,
        reference_path,
        label_map,
        fieldnames
    )


    # --------------------------------------------------------
    # Create TEST
    # --------------------------------------------------------

    create_split(
        "test",
        test_images,
        TEST_DIR,
        reference_path,
        label_map,
        fieldnames
    )


    # ========================================================
    # VERIFY
    # ========================================================

    verify_split(
        "train",
        TRAIN_DIR,
        TRAIN_COUNT
    )


    verify_split(
        "validation",
        VALIDATION_DIR,
        VALIDATION_COUNT
    )


    verify_split(
        "test",
        TEST_DIR,
        TEST_COUNT
    )


    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 70)
    print(
        "DATASET SPLIT COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)

    print()

    print(
        "Original dataset : 5000"
    )

    print(
        "Train            : 3500"
    )

    print(
        "Validation       : 750"
    )

    print(
        "Test             : 750"
    )

    print()

    print(
        "Each split:"
    )

    print(
        "  Reference : 1"
    )

    print(
        "  Search    : respective count"
    )

    print(
        "  labels.csv: respective count"
    )

    print()

    print(
        "Original finfet_5000 dataset "
        "is NOT modified."
    )

    print()

    print(
        f"Train      : {TRAIN_DIR}"
    )

    print(
        f"Validation : {VALIDATION_DIR}"
    )

    print(
        f"Test       : {TEST_DIR}"
    )

    print()

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()