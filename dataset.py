import csv
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# IMAGE SETTINGS
# ============================================================

IMAGE_SIZE = 224


# ============================================================
# FINFET DATASET
# ============================================================

class FinFETDataset(Dataset):

    def __init__(
        self,
        split="train",
        image_size=IMAGE_SIZE
    ):

        self.split = split
        self.image_size = image_size

        # ----------------------------------------------------
        # Dataset paths
        # ----------------------------------------------------

        self.dataset_dir = (
            PROJECT_ROOT
            / "data"
            / split
        )

        self.reference_dir = (
            self.dataset_dir
            / "reference"
        )

        self.search_dir = (
            self.dataset_dir
            / "search"
        )

        self.label_file = (
            self.dataset_dir
            / "labels.csv"
        )

        # ----------------------------------------------------
        # Check folders
        # ----------------------------------------------------

        if not self.dataset_dir.exists():

            raise FileNotFoundError(
                f"\nDataset folder not found:\n"
                f"{self.dataset_dir}"
            )

        if not self.reference_dir.exists():

            raise FileNotFoundError(
                f"\nReference folder not found:\n"
                f"{self.reference_dir}"
            )

        if not self.search_dir.exists():

            raise FileNotFoundError(
                f"\nSearch folder not found:\n"
                f"{self.search_dir}"
            )

        if not self.label_file.exists():

            raise FileNotFoundError(
                f"\nlabels.csv not found:\n"
                f"{self.label_file}"
            )

        # ----------------------------------------------------
        # Find reference image
        # ----------------------------------------------------

        reference_images = sorted(
            self.reference_dir.glob("*.png")
        )

        if len(reference_images) != 1:

            raise ValueError(
                "\nExpected exactly ONE reference image.\n"
                f"Folder: {self.reference_dir}\n"
                f"Found : {len(reference_images)}"
            )

        self.reference_path = (
            reference_images[0]
        )

        # ----------------------------------------------------
        # Read labels
        # ----------------------------------------------------

        self.samples = []

        with open(
            self.label_file,
            "r",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(
                file
            )

            if reader.fieldnames is None:

                raise ValueError(
                    "\nlabels.csv has no header."
                )

            # ------------------------------------------------
            # Clean column names
            # ------------------------------------------------

            fieldnames = []

            for column in reader.fieldnames:

                if column is None:
                    continue

                clean_column = (
                    column
                    .strip()
                    .lower()
                )

                fieldnames.append(
                    clean_column
                )

            print()
            print("=" * 60)
            print("CSV HEADER")
            print("=" * 60)

            print(
                fieldnames
            )

            print(
                "=" * 60)

            # ------------------------------------------------
            # Detect search image column
            # ------------------------------------------------

            search_column = (
                self.find_column(
                    fieldnames,
                    [
                        "search_image",
                        "search",
                        "image",
                        "image_name",
                        "filename",
                        "file_name"
                    ]
                )
            )

            if search_column is None:

                raise ValueError(
                    "\nCould not find search image "
                    "column in labels.csv.\n\n"
                    f"Available columns:\n"
                    f"{fieldnames}"
                )

            # ------------------------------------------------
            # Detect X
            # ------------------------------------------------

            x_column = (
                self.find_column(
                    fieldnames,
                    [
                        "x",
                        "search_x",
                        "target_x",
                        "target_x_position",
                        "bbox_x"
                    ]
                )
            )

            # ------------------------------------------------
            # Detect Y
            # ------------------------------------------------

            y_column = (
                self.find_column(
                    fieldnames,
                    [
                        "y",
                        "search_y",
                        "target_y",
                        "target_y_position",
                        "bbox_y"
                    ]
                )
            )

            # ------------------------------------------------
            # Detect Width
            # ------------------------------------------------

            width_column = (
                self.find_column(
                    fieldnames,
                    [
                        "width",
                        "search_width",
                        "target_width",
                        "bbox_width",
                        "w"
                    ]
                )
            )

            # ------------------------------------------------
            # Detect Height
            # ------------------------------------------------

            height_column = (
                self.find_column(
                    fieldnames,
                    [
                        "height",
                        "search_height",
                        "target_height",
                        "bbox_height",
                        "h"
                    ]
                )
            )

            # ------------------------------------------------
            # Print detected columns
            # ------------------------------------------------

            print()
            print("=" * 60)
            print("DETECTED LABEL COLUMNS")
            print("=" * 60)

            print(
                f"Search : {search_column}"
            )

            print(
                f"X      : {x_column}"
            )

            print(
                f"Y      : {y_column}"
            )

            print(
                f"Width  : {width_column}"
            )

            print(
                f"Height : {height_column}"
            )

            print(
                "=" * 60
            )
            print()

            # ------------------------------------------------
            # Check coordinates
            # ------------------------------------------------

            if (
                x_column is None
                or
                y_column is None
                or
                width_column is None
                or
                height_column is None
            ):

                raise ValueError(
                    "\nCould not detect all "
                    "bounding-box columns.\n\n"
                    f"Available columns:\n"
                    f"{fieldnames}\n\n"
                    "Expected something like:\n"
                    "x,y,width,height\n"
                    "OR\n"
                    "search_x,search_y,"
                    "search_width,search_height"
                )

            # ------------------------------------------------
            # Read every row
            # ------------------------------------------------

            for original_row in reader:

                # --------------------------------------------
                # Normalize row keys
                # --------------------------------------------

                row = {}

                for key, value in original_row.items():

                    if key is None:
                        continue

                    clean_key = (
                        key
                        .strip()
                        .lower()
                    )

                    row[
                        clean_key
                    ] = (
                        value.strip()
                        if isinstance(
                            value,
                            str
                        )
                        else value
                    )

                # --------------------------------------------
                # Search image name
                # --------------------------------------------

                search_name = (
                    row.get(
                        search_column
                    )
                )

                if not search_name:

                    raise ValueError(
                        "\nEmpty search image "
                        "name found in labels.csv."
                    )

                search_path = (
                    self.search_dir
                    /
                    search_name
                )

                # --------------------------------------------
                # Check image
                # --------------------------------------------

                if not search_path.exists():

                    raise FileNotFoundError(
                        "\nSearch image missing:\n"
                        f"{search_path}"
                    )

                # --------------------------------------------
                # Read target
                # --------------------------------------------

                try:

                    x = float(
                        row[
                            x_column
                        ]
                    )

                    y = float(
                        row[
                            y_column
                        ]
                    )

                    width = float(
                        row[
                            width_column
                        ]
                    )

                    height = float(
                        row[
                            height_column
                        ]
                    )

                except (
                    KeyError,
                    TypeError,
                    ValueError
                ) as error:

                    raise ValueError(
                        "\nInvalid target values "
                        f"for {search_name}\n"
                        f"Error: {error}"
                    )

                # --------------------------------------------
                # Store sample
                # --------------------------------------------

                self.samples.append(
                    {
                        "search_path":
                            search_path,

                        "x":
                            x,

                        "y":
                            y,

                        "width":
                            width,

                        "height":
                            height
                    }
                )

        # ----------------------------------------------------
        # Check samples
        # ----------------------------------------------------

        if len(self.samples) == 0:

            raise ValueError(
                f"\nNo samples found in:\n"
                f"{self.label_file}"
            )

        # ----------------------------------------------------
        # Dataset information
        # ----------------------------------------------------

        print()
        print("=" * 60)
        print("FINFET DATASET LOADED")
        print("=" * 60)

        print(
            f"Split       : {self.split}"
        )

        print(
            f"Samples     : {len(self.samples)}"
        )

        print(
            f"Reference   : "
            f"{self.reference_path.name}"
        )

        print(
            f"Image size  : "
            f"{self.image_size} x "
            f"{self.image_size}"
        )

        print(
            "=" * 60
        )
        print()

    # ========================================================
    # FIND COLUMN
    # ========================================================

    @staticmethod
    def find_column(
        columns,
        candidates
    ):

        for candidate in candidates:

            if candidate in columns:

                return candidate

        return None

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(
            self.samples
        )

    # ========================================================
    # LOAD IMAGE
    # ========================================================

    def load_image(
        self,
        image_path
    ):

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise RuntimeError(
                "\nCould not read image:\n"
                f"{image_path}"
            )

        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            (
                self.image_size,
                self.image_size
            ),
            interpolation=cv2.INTER_AREA
        )

        # ----------------------------------------------------
        # uint8 -> float32
        # ----------------------------------------------------

        image = (
            image.astype(
                "float32"
            )
            /
            255.0
        )

        # ----------------------------------------------------
        # NumPy -> Tensor
        # H x W -> 1 x H x W
        # ----------------------------------------------------

        image = torch.from_numpy(
            image
        )

        image = image.unsqueeze(
            0
        )

        return image

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(
        self,
        index
    ):

        sample = (
            self.samples[index]
        )

        # ----------------------------------------------------
        # Reference
        # ----------------------------------------------------

        reference = (
            self.load_image(
                self.reference_path
            )
        )

        # ----------------------------------------------------
        # Search
        # ----------------------------------------------------

        search = (
            self.load_image(
                sample["search_path"]
            )
        )

        # ----------------------------------------------------
        # Read ORIGINAL search image size
        # ----------------------------------------------------

        search_image = cv2.imread(
            str(
                sample[
                    "search_path"
                ]
            ),
            cv2.IMREAD_GRAYSCALE
        )

        if search_image is None:

            raise RuntimeError(
                "Could not read search image."
            )

        original_height, original_width = (
            search_image.shape
        )

        # ----------------------------------------------------
        # Coordinate scaling
        # ----------------------------------------------------

        scale_x = (
            self.image_size
            /
            float(original_width)
        )

        scale_y = (
            self.image_size
            /
            float(original_height)
        )

        x = (
            sample["x"]
            *
            scale_x
        )

        y = (
            sample["y"]
            *
            scale_y
        )

        width = (
            sample["width"]
            *
            scale_x
        )

        height = (
            sample["height"]
            *
            scale_y
        )

        # ----------------------------------------------------
        # Clamp coordinates
        # ----------------------------------------------------

        x = max(
            0.0,
            min(
                x,
                float(
                    self.image_size
                )
            )
        )

        y = max(
            0.0,
            min(
                y,
                float(
                    self.image_size
                )
            )
        )

        width = max(
            0.0,
            min(
                width,
                float(
                    self.image_size
                )
            )
        )

        height = max(
            0.0,
            min(
                height,
                float(
                    self.image_size
                )
            )
        )

        # ----------------------------------------------------
        # Normalize target
        #
        # [x, y, width, height]
        # range = 0 to 1
        # ----------------------------------------------------

        target = torch.tensor(
            [
                x / self.image_size,
                y / self.image_size,
                width / self.image_size,
                height / self.image_size
            ],
            dtype=torch.float32
        )

        # ----------------------------------------------------
        # Return
        # ----------------------------------------------------

        return {
            "reference":
                reference,

            "search":
                search,

            "target":
                target,

            "search_name":
                sample[
                    "search_path"
                ].name
        }


# ============================================================
# DATALOADER
# ============================================================

def create_dataloader(
    split,
    batch_size=4,
    shuffle=False,
    num_workers=0
):

    dataset = (
        FinFETDataset(
            split=split,
            image_size=IMAGE_SIZE
        )
    )

    loader = (
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available()
        )
    )

    return loader


# ============================================================
# TEST ONE DATASET
# ============================================================

def test_split(
    split,
    batch_size=4,
    shuffle=False
):

    print()
    print(
        "=" * 60
    )

    print(
        f"TESTING {split.upper()}"
    )

    print(
        "=" * 60
    )

    loader = (
        create_dataloader(
            split=split,
            batch_size=batch_size,
            shuffle=shuffle
        )
    )

    # --------------------------------------------------------
    # Get first batch
    # --------------------------------------------------------

    batch = next(
        iter(loader)
    )

    print()
    print(
        "Batch information:"
    )

    print(
        "Reference shape :",
        batch[
            "reference"
        ].shape
    )

    print(
        "Search shape    :",
        batch[
            "search"
        ].shape
    )

    print(
        "Target shape    :",
        batch[
            "target"
        ].shape
    )

    print(
        "First target    :",
        batch[
            "target"
        ][0]
    )

    print(
        "First search    :",
        batch[
            "search_name"
        ][0]
    )

    print()

    return loader


# ============================================================
# COMPLETE DATASET TEST
# ============================================================

def test_dataset():

    print()
    print("=" * 70)
    print(
        "FINFET DATASET LOADER TEST"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_loader = (
        test_split(
            split="train",
            batch_size=4,
            shuffle=True
        )
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    validation_loader = (
        test_split(
            split="validation",
            batch_size=4,
            shuffle=False
        )
    )

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    test_loader = (
        test_split(
            split="test",
            batch_size=4,
            shuffle=False
        )
    )

    # --------------------------------------------------------
    # Dataset sizes
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "FINAL DATASET CHECK"
    )
    print("=" * 70)

    print()

    print(
        "Train samples      :",
        len(
            train_loader.dataset
        )
    )

    print(
        "Validation samples :",
        len(
            validation_loader.dataset
        )
    )

    print(
        "Test samples       :",
        len(
            test_loader.dataset
        )
    )

    print()

    # --------------------------------------------------------
    # Expected counts
    # --------------------------------------------------------

    if len(
        train_loader.dataset
    ) != 3500:

        raise RuntimeError(
            "Train dataset must contain 3500 samples."
        )

    if len(
        validation_loader.dataset
    ) != 750:

        raise RuntimeError(
            "Validation dataset must contain 750 samples."
        )

    if len(
        test_loader.dataset
    ) != 750:

        raise RuntimeError(
            "Test dataset must contain 750 samples."
        )

    print(
        "Train      : 3500 OK"
    )

    print(
        "Validation : 750 OK"
    )

    print(
        "Test       : 750 OK"
    )

    print()

    print("=" * 70)
    print(
        "DATASET LOADER TEST COMPLETED SUCCESSFULLY"
    )
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    test_dataset()
