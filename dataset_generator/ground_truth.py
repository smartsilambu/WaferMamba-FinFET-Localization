import csv
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = 1000

OUTPUT_CSV_NAME = "labels.csv"


# ============================================================
# CREATE ONE GROUND-TRUTH RECORD
# ============================================================

def create_ground_truth_record(
    image_id,
    architecture,
    x,
    y,
    top_left_x,
    top_left_y,
    target_width,
    target_height
):
    """
    Create one ground-truth dictionary.
    """

    return {
        "image_id": image_id,
        "architecture": architecture,
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "top_left_x": int(top_left_x),
        "top_left_y": int(top_left_y),
        "target_width": int(target_width),
        "target_height": int(target_height)
    }


# ============================================================
# SAVE GROUND TRUTH CSV
# ============================================================

def save_ground_truth(
    records,
    output_csv
):
    """
    Save ground-truth records into CSV.
    """

    output_csv = Path(
        output_csv
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "image_id",
        "architecture",
        "x",
        "y",
        "top_left_x",
        "top_left_y",
        "target_width",
        "target_height"
    ]

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            records
        )

    print(
        f"Ground truth saved: {output_csv}"
    )


# ============================================================
# CREATE TEST LABEL
# ============================================================

def create_test_label():
    """
    Create one example label using the result
    from wide_search_generator.py.
    """

    record = create_ground_truth_record(
        image_id="search_00001",
        architecture="DRAM",
        x=50.00,
        y=173.00,
        top_left_x=0,
        top_left_y=123,
        target_width=100,
        target_height=100
    )

    return record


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

    output_directory = (
        project_root
        / "data"
        / "train"
    )

    output_csv = (
        output_directory
        / OUTPUT_CSV_NAME
    )

    # --------------------------------------------------------
    # Create test record
    # --------------------------------------------------------

    record = create_test_label()

    records = [
        record
    ]

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    save_ground_truth(
        records,
        output_csv
    )

    print()
    print("=" * 60)
    print("GROUND TRUTH TEST COMPLETED")
    print("=" * 60)

    print(
        f"Image ID : {record['image_id']}"
    )

    print(
        f"Architecture : "
        f"{record['architecture']}"
    )

    print(
        f"X : {record['x']}"
    )

    print(
        f"Y : {record['y']}"
    )

    print(
        f"Target size : "
        f"{record['target_width']} x "
        f"{record['target_height']}"
    )

    print("=" * 60)