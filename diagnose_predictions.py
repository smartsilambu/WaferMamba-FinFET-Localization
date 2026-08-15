import json
from pathlib import Path

import numpy as np


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULT_FILE = (
    PROJECT_ROOT
    / "results"
    / "test"
    / "test_results.json"
)


# ============================================================
# PRINT HEADER
# ============================================================

def header(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD JSON
# ============================================================

def load_results():

    if not RESULT_FILE.exists():

        raise FileNotFoundError(
            f"\nResult file not found:\n"
            f"{RESULT_FILE}\n\n"
            f"Run this first:\n"
            f"py test.py"
        )

    with open(
        RESULT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    return data


# ============================================================
# FIND PREDICTIONS / TARGETS
# ============================================================

def find_array(
    data,
    possible_keys
):

    if isinstance(data, dict):

        for key in possible_keys:

            if key in data:

                value = data[key]

                if isinstance(
                    value,
                    list
                ):

                    return np.asarray(
                        value,
                        dtype=np.float64
                    )

        for value in data.values():

            result = find_array(
                value,
                possible_keys
            )

            if result is not None:

                return result

    elif isinstance(data, list):

        for item in data:

            result = find_array(
                item,
                possible_keys
            )

            if result is not None:

                return result

    return None


# ============================================================
# IOU
# ============================================================

def calculate_iou(
    prediction,
    target
):

    px1 = prediction[:, 0]

    py1 = prediction[:, 1]

    px2 = (
        prediction[:, 0]
        +
        prediction[:, 2]
    )

    py2 = (
        prediction[:, 1]
        +
        prediction[:, 3]
    )

    tx1 = target[:, 0]

    ty1 = target[:, 1]

    tx2 = (
        target[:, 0]
        +
        target[:, 2]
    )

    ty2 = (
        target[:, 1]
        +
        target[:, 3]
    )

    ix1 = np.maximum(
        px1,
        tx1
    )

    iy1 = np.maximum(
        py1,
        ty1
    )

    ix2 = np.minimum(
        px2,
        tx2
    )

    iy2 = np.minimum(
        py2,
        ty2
    )

    iw = np.maximum(
        ix2 - ix1,
        0.0
    )

    ih = np.maximum(
        iy2 - iy1,
        0.0
    )

    intersection = (
        iw * ih
    )

    pred_area = (
        np.maximum(
            prediction[:, 2],
            0.0
        )
        *
        np.maximum(
            prediction[:, 3],
            0.0
        )
    )

    target_area = (
        np.maximum(
            target[:, 2],
            0.0
        )
        *
        np.maximum(
            target[:, 3],
            0.0
        )
    )

    union = (
        pred_area
        +
        target_area
        -
        intersection
    )

    return (
        intersection
        /
        (union + 1e-8)
    )


# ============================================================
# CORRELATION
# ============================================================

def safe_correlation(
    a,
    b
):

    if (
        np.std(a) < 1e-12
        or
        np.std(b) < 1e-12
    ):

        return 0.0

    return float(
        np.corrcoef(
            a,
            b
        )[0, 1]
    )


# ============================================================
# COLLAPSE SCORE
# ============================================================

def collapse_score(
    pred_std,
    target_std
):

    ratio = (
        pred_std
        /
        (target_std + 1e-12)
    )

    return ratio


# ============================================================
# MAIN
# ============================================================

def main():

    header(
        "WAFERMAMBA ADVANCED PREDICTION DIAGNOSTIC"
    )

    print(
        f"Result file : {RESULT_FILE}"
    )

    data = load_results()

    # ========================================================
    # FIND DATA
    # ========================================================

    prediction = find_array(
        data,
        [
            "predictions",
            "prediction",
            "preds",
            "outputs"
        ]
    )

    target = find_array(
        data,
        [
            "targets",
            "target",
            "ground_truth",
            "ground_truths",
            "labels"
        ]
    )

    if prediction is None:

        raise RuntimeError(
            "Could not find prediction array "
            "inside test_results.json."
        )

    if target is None:

        raise RuntimeError(
            "Could not find target array "
            "inside test_results.json."
        )

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    )

    target = np.asarray(
        target,
        dtype=np.float64
    )

    # ========================================================
    # SHAPE
    # ========================================================

    header(
        "DATA SHAPE"
    )

    print(
        f"Prediction shape : "
        f"{prediction.shape}"
    )

    print(
        f"Target shape     : "
        f"{target.shape}"
    )

    if prediction.ndim != 2:

        raise RuntimeError(
            "Prediction must have shape [N,4]."
        )

    if target.ndim != 2:

        raise RuntimeError(
            "Target must have shape [N,4]."
        )

    if prediction.shape[1] != 4:

        raise RuntimeError(
            "Prediction must contain "
            "[X,Y,W,H]."
        )

    if target.shape[1] != 4:

        raise RuntimeError(
            "Target must contain "
            "[X,Y,W,H]."
        )

    n = min(
        len(prediction),
        len(target)
    )

    prediction = prediction[:n]

    target = target[:n]

    print(
        f"Samples          : {n}"
    )

    # ========================================================
    # BASIC STATISTICS
    # ========================================================

    header(
        "PREDICTION STATISTICS"
    )

    names = [
        "X",
        "Y",
        "Width",
        "Height"
    ]

    pred_mean = np.mean(
        prediction,
        axis=0
    )

    pred_std = np.std(
        prediction,
        axis=0
    )

    pred_min = np.min(
        prediction,
        axis=0
    )

    pred_max = np.max(
        prediction,
        axis=0
    )

    for i, name in enumerate(names):

        print(
            f"{name:<7} "
            f"mean={pred_mean[i]:.6f}  "
            f"std={pred_std[i]:.6f}  "
            f"min={pred_min[i]:.6f}  "
            f"max={pred_max[i]:.6f}"
        )

    # ========================================================
    # TARGET STATISTICS
    # ========================================================

    header(
        "GROUND TRUTH STATISTICS"
    )

    target_mean = np.mean(
        target,
        axis=0
    )

    target_std = np.std(
        target,
        axis=0
    )

    target_min = np.min(
        target,
        axis=0
    )

    target_max = np.max(
        target,
        axis=0
    )

    for i, name in enumerate(names):

        print(
            f"{name:<7} "
            f"mean={target_mean[i]:.6f}  "
            f"std={target_std[i]:.6f}  "
            f"min={target_min[i]:.6f}  "
            f"max={target_max[i]:.6f}"
        )

    # ========================================================
    # MAE
    # ========================================================

    header(
        "MAE ANALYSIS"
    )

    abs_error = np.abs(
        prediction
        -
        target
    )

    mae = np.mean(
        abs_error,
        axis=0
    )

    for i, name in enumerate(names):

        print(
            f"{name:<7}: "
            f"{mae[i]:.6f}"
        )

    # ========================================================
    # PIXEL MAE
    # ========================================================

    print()

    print(
        "MAE in pixels "
        "(224 x 224 image):"
    )

    for i, name in enumerate(names):

        print(
            f"{name:<7}: "
            f"{mae[i] * 224:.3f} px"
        )

    # ========================================================
    # CENTER ERROR
    # ========================================================

    pred_center_x = (
        prediction[:, 0]
        +
        prediction[:, 2] / 2.0
    )

    pred_center_y = (
        prediction[:, 1]
        +
        prediction[:, 3] / 2.0
    )

    target_center_x = (
        target[:, 0]
        +
        target[:, 2] / 2.0
    )

    target_center_y = (
        target[:, 1]
        +
        target[:, 3] / 2.0
    )

    center_distance = np.sqrt(
        (
            pred_center_x
            -
            target_center_x
        ) ** 2
        +
        (
            pred_center_y
            -
            target_center_y
        ) ** 2
    )

    header(
        "CENTER ERROR"
    )

    print(
        f"Mean center error       : "
        f"{np.mean(center_distance):.6f}"
    )

    print(
        f"Mean center error pixels : "
        f"{np.mean(center_distance) * 224:.3f} px"
    )

    print(
        f"Maximum center error     : "
        f"{np.max(center_distance):.6f}"
    )

    # ========================================================
    # IOU
    # ========================================================

    iou = calculate_iou(
        prediction,
        target
    )

    header(
        "IOU ANALYSIS"
    )

    print(
        f"Mean IoU : "
        f"{np.mean(iou):.6f}"
    )

    print(
        f"Median IoU : "
        f"{np.median(iou):.6f}"
    )

    for threshold in [
        0.10,
        0.25,
        0.50,
        0.75
    ]:

        accuracy = (
            np.mean(
                iou >= threshold
            )
            *
            100.0
        )

        print(
            f"IoU >= {threshold:.2f} : "
            f"{accuracy:.2f}%"
        )

    # ========================================================
    # CORRELATION
    # ========================================================

    header(
        "POSITION CORRELATION"
    )

    corr_x = safe_correlation(
        prediction[:, 0],
        target[:, 0]
    )

    corr_y = safe_correlation(
        prediction[:, 1],
        target[:, 1]
    )

    print(
        f"X correlation : "
        f"{corr_x:.6f}"
    )

    print(
        f"Y correlation : "
        f"{corr_y:.6f}"
    )

    # ========================================================
    # VARIANCE RATIO
    # ========================================================

    header(
        "SPATIAL VARIANCE ANALYSIS"
    )

    ratio_x = collapse_score(
        pred_std[0],
        target_std[0]
    )

    ratio_y = collapse_score(
        pred_std[1],
        target_std[1]
    )

    print(
        f"Prediction X std : "
        f"{pred_std[0]:.8f}"
    )

    print(
        f"Target X std     : "
        f"{target_std[0]:.8f}"
    )

    print(
        f"X variance ratio : "
        f"{ratio_x:.8f}"
    )

    print()

    print(
        f"Prediction Y std : "
        f"{pred_std[1]:.8f}"
    )

    print(
        f"Target Y std     : "
        f"{target_std[1]:.8f}"
    )

    print(
        f"Y variance ratio : "
        f"{ratio_y:.8f}"
    )

    # ========================================================
    # UNIQUE PREDICTIONS
    # ========================================================

    rounded_predictions = np.round(
        prediction,
        decimals=5
    )

    unique_predictions = np.unique(
        rounded_predictions,
        axis=0
    )

    header(
        "PREDICTION DIVERSITY"
    )

    print(
        f"Unique predictions "
        f"(5 decimals): "
        f"{len(unique_predictions)}"
    )

    print(
        f"Total predictions : "
        f"{n}"
    )

    diversity = (
        len(unique_predictions)
        /
        max(n, 1)
    )

    print(
        f"Diversity ratio   : "
        f"{diversity:.6f}"
    )

    # ========================================================
    # COLLAPSE DECISION
    # ========================================================

    header(
        "COLLAPSE DIAGNOSIS"
    )

    collapse_x = (
        ratio_x < 0.10
    )

    collapse_y = (
        ratio_y < 0.10
    )

    if (
        collapse_x
        and
        collapse_y
    ):

        print(
            "STATUS : SEVERE SPATIAL COLLAPSE"
        )

        print()

        print(
            "The model is producing nearly "
            "the same X/Y position for "
            "different samples."
        )

    elif (
        collapse_x
        or
        collapse_y
    ):

        print(
            "STATUS : PARTIAL SPATIAL COLLAPSE"
        )

    else:

        print(
            "STATUS : NO SEVERE SPATIAL COLLAPSE"
        )

    # ========================================================
    # FIRST 20
    # ========================================================

    header(
        "FIRST 20 PREDICTIONS VS TARGETS"
    )

    print(
        "ID | Pred X  Pred Y  Pred W  Pred H "
        "| GT X    GT Y    GT W    GT H"
    )

    print(
        "-" * 75
    )

    limit = min(
        20,
        n
    )

    for i in range(limit):

        p = prediction[i]

        t = target[i]

        print(
            f"{i:2d} | "
            f"{p[0]:.4f}  "
            f"{p[1]:.4f}  "
            f"{p[2]:.4f}  "
            f"{p[3]:.4f} | "
            f"{t[0]:.4f}  "
            f"{t[1]:.4f}  "
            f"{t[2]:.4f}  "
            f"{t[3]:.4f}"
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    header(
        "FINAL DIAGNOSTIC SUMMARY"
    )

    print(
        f"Samples              : {n}"
    )

    print(
        f"X MAE                : {mae[0]:.6f}"
    )

    print(
        f"Y MAE                : {mae[1]:.6f}"
    )

    print(
        f"Mean IoU             : {np.mean(iou):.6f}"
    )

    print(
        f"IoU >= 0.50          : "
        f"{np.mean(iou >= 0.50) * 100:.2f}%"
    )

    print(
        f"X correlation        : {corr_x:.6f}"
    )

    print(
        f"Y correlation        : {corr_y:.6f}"
    )

    print(
        f"X variance ratio     : {ratio_x:.6f}"
    )

    print(
        f"Y variance ratio     : {ratio_y:.6f}"
    )

    print(
        f"Prediction diversity : {diversity:.6f}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "This diagnostic script only "
        "measures model behaviour."
    )

    print(
        "Changing this file does NOT "
        "train or improve the model."
    )

    print(
        "To actually fix spatial collapse, "
        "the model/training pipeline must "
        "be changed."
    )

    print()
    print(
        "DIAGNOSTIC COMPLETED"
    )
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()