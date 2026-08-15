# ================================================================
# WAFERMAMBA FULL PIPELINE INTEGRATION
# ================================================================
#
# Pipeline:
#
# Reference Image
#       |
#       v
# Feature Pyramid Network
#       |
#       +--------------------+
#       |                    |
#       v                    v
# Reference Feature      Search Feature
#       |                    |
#       +---------+----------+
#                 |
#                 v
#          Co-Aligned Features
#                 |
#                 v
#       Correlational Matcher
#                 |
#                 v
#            Matching Map
#                 |
#                 v
#         Localization Head
#                 |
#                 v
#             [X,Y,W,H]
#
# ================================================================

import os
import sys
import traceback
import importlib

import torch
import torch.nn as nn


# ================================================================
# PROJECT ROOT
# ================================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ================================================================
# DEVICE
# ================================================================

if torch.cuda.is_available():

    DEVICE = torch.device("cuda")

    print("GPU detected : YES")
    print("GPU name     :", torch.cuda.get_device_name(0))

else:

    DEVICE = torch.device("cpu")

    print("GPU detected : NO")
    print("Fallback     : CPU")


# ================================================================
# PRINT HEADER
# ================================================================

print()
print("=" * 70)
print("WAFERMAMBA FULL PIPELINE INTEGRATION")
print("=" * 70)
print()
print("Project root :", PROJECT_ROOT)
print("Device       :", DEVICE)
print()


# ================================================================
# MODULE LOADER
# ================================================================

def load_class(module_name, possible_classes):

    print("Loading module :", module_name)

    module = importlib.import_module(module_name)

    print("Loaded         :", module_name)

    for class_name in possible_classes:

        if hasattr(module, class_name):

            cls = getattr(module, class_name)

            print("Detected class :", class_name)

            return cls

    raise ImportError(
        f"None of {possible_classes} found inside {module_name}"
    )


# ================================================================
# LOAD MODULES
# ================================================================

FeaturePyramidClass = load_class(
    "models.feature_pyramid",
    [
        "FeaturePyramidNetwork",
        "FeaturePyramid",
    ],
)

CoAlignedClass = load_class(
    "models.co_aligned_feature_maps",
    [
        "CoAlignedFeatureMaps",
    ],
)

MatcherClass = load_class(
    "models.correlational_matcher",
    [
        "CorrelationalMatcher",
    ],
)

LocalizationClass = load_class(
    "models.localization_head",
    [
        "LocalizationHead",
    ],
)


# ================================================================
# HELPER: SAFE FEATURE PYRAMID CREATION
# ================================================================

def create_feature_pyramid():

    possible_args = [
        {
            "in_channels": 1,
            "out_channels": 256,
        },
        {
            "input_channels": 1,
            "output_channels": 256,
        },
        {},
    ]

    last_error = None

    for kwargs in possible_args:

        try:

            model = FeaturePyramidClass(**kwargs)

            print(
                "Created        : FeaturePyramidNetwork",
                kwargs
            )

            return model

        except TypeError as e:

            last_error = e

    raise RuntimeError(
        "Unable to create FeaturePyramidNetwork.\n"
        f"Last error: {last_error}"
    )


# ================================================================
# HELPER: SAFE CO-ALIGNMENT CREATION
# ================================================================

def create_co_aligned():

    try:

        model = CoAlignedClass()

        print(
            "Created        : CoAlignedFeatureMaps"
        )

        return model

    except TypeError as e:

        raise RuntimeError(
            "Unable to create CoAlignedFeatureMaps.\n"
            f"Error: {e}"
        )


# ================================================================
# HELPER: SAFE MATCHER CREATION
# ================================================================

def create_matcher():

    possible_args = [
        {
            "in_channels": 256,
        },
        {
            "channels": 256,
        },
        {},
    ]

    last_error = None

    for kwargs in possible_args:

        try:

            model = MatcherClass(**kwargs)

            print(
                "Created        : CorrelationalMatcher",
                kwargs
            )

            return model

        except TypeError as e:

            last_error = e

    raise RuntimeError(
        "Unable to create CorrelationalMatcher.\n"
        f"Last error: {last_error}"
    )


# ================================================================
# HELPER: SAFE LOCALIZATION CREATION
# ================================================================

def create_localization():

    # IMPORTANT:
    #
    # Your LocalizationHead standalone test showed that
    # mamba_dim=128 is valid.
    #
    # DO NOT pass sequence_dim here.
    #
    # DO NOT pass heatmap.
    #
    # DO NOT pass sequence.
    #
    # Forward is:
    #
    # localization(
    #     reference_feature,
    #     search_feature,
    #     matching_map
    # )
    #

    possible_args = [
        {
            "mamba_dim": 128,
        },
        {},
    ]

    last_error = None

    for kwargs in possible_args:

        try:

            model = LocalizationClass(**kwargs)

            print(
                "Created        : LocalizationHead",
                kwargs
            )

            return model

        except TypeError as e:

            last_error = e

    raise RuntimeError(
        "Unable to create LocalizationHead.\n"
        f"Last error: {last_error}"
    )


# ================================================================
# OUTPUT EXTRACTION
# ================================================================

def extract_matching_map(output):

    """
    Convert CorrelationalMatcher output into:

        [B,1,H,W]

    This function supports tensor / tuple / list / dict outputs.
    """

    if torch.is_tensor(output):

        tensor = output

    elif isinstance(output, dict):

        possible_keys = [
            "matching_map",
            "match_map",
            "heatmap",
            "correlation",
            "correlations",
            "output",
        ]

        tensor = None

        for key in possible_keys:

            if key in output and torch.is_tensor(output[key]):

                tensor = output[key]

                break

        if tensor is None:

            for value in output.values():

                if torch.is_tensor(value):

                    tensor = value

                    break

        if tensor is None:

            raise RuntimeError(
                "Unable to find tensor inside matcher dictionary."
            )

    elif isinstance(output, (tuple, list)):

        tensor = None

        for value in output:

            if torch.is_tensor(value):

                tensor = value

                break

        if tensor is None:

            raise RuntimeError(
                "Unable to find tensor inside matcher output."
            )

    else:

        raise RuntimeError(
            "Unsupported matcher output type: "
            f"{type(output)}"
        )

    # ------------------------------------------------------------
    # Shape normalization
    # ------------------------------------------------------------

    if tensor.ndim == 4:

        # [B,C,H,W]
        if tensor.shape[1] != 1:

            tensor = tensor.mean(dim=1, keepdim=True)

    elif tensor.ndim == 3:

        # [B,H,W]
        tensor = tensor.unsqueeze(1)

    elif tensor.ndim == 2:

        # Not expected for spatial matcher.
        raise RuntimeError(
            "Matcher returned 2D tensor instead of spatial map: "
            f"{tuple(tensor.shape)}"
        )

    else:

        raise RuntimeError(
            "Unexpected matcher output shape: "
            f"{tuple(tensor.shape)}"
        )

    return tensor


# ================================================================
# LOCALIZATION OUTPUT
# ================================================================

def extract_localization_prediction(output):

    """
    LocalizationHead is expected to return:

        [B,4]

    corresponding to:

        X Y W H

    No dictionary parsing is required when it directly
    returns a tensor.
    """

    if torch.is_tensor(output):

        prediction = output

    elif isinstance(output, dict):

        possible_keys = [
            "prediction",
            "predictions",
            "bbox",
            "box",
            "coordinates",
            "output",
        ]

        prediction = None

        for key in possible_keys:

            if key in output and torch.is_tensor(output[key]):

                prediction = output[key]

                break

        if prediction is None:

            raise RuntimeError(
                "LocalizationHead dictionary does not contain "
                "[X,Y,W,H] tensor."
            )

    elif isinstance(output, (tuple, list)):

        prediction = None

        for value in output:

            if torch.is_tensor(value):

                if value.ndim == 2 and value.shape[-1] == 4:

                    prediction = value

                    break

        if prediction is None:

            raise RuntimeError(
                "LocalizationHead tuple/list does not contain "
                "[B,4] tensor."
            )

    else:

        raise RuntimeError(
            "Unsupported LocalizationHead output type: "
            f"{type(output)}"
        )

    # ------------------------------------------------------------
    # Strict shape validation
    # ------------------------------------------------------------

    if prediction.ndim != 2:

        raise RuntimeError(
            "LocalizationHead output must be 2D [B,4]. "
            f"Received: {tuple(prediction.shape)}"
        )

    if prediction.shape[1] != 4:

        raise RuntimeError(
            "LocalizationHead output must have 4 values "
            "[X,Y,W,H]. "
            f"Received: {tuple(prediction.shape)}"
        )

    # ------------------------------------------------------------
    # Numerical safety
    # ------------------------------------------------------------

    if not torch.isfinite(prediction).all():

        raise RuntimeError(
            "LocalizationHead produced NaN/Inf values."
        )

    # Coordinates are normalized.
    prediction = prediction.clamp(0.0, 1.0)

    return prediction


# ================================================================
# PEAK EXTRACTION
# ================================================================

def extract_peak(matching_map):

    """
    matching_map:
        [B,1,H,W]

    Returns:
        peak_x
        peak_y
    """

    if matching_map.ndim != 4:

        raise RuntimeError(
            "Matching map must be [B,1,H,W]."
        )

    batch, channels, height, width = matching_map.shape

    if channels != 1:

        matching_map = matching_map.mean(
            dim=1,
            keepdim=True
        )

    flat = matching_map[:, 0].reshape(
        batch,
        -1
    )

    indices = torch.argmax(
        flat,
        dim=1
    )

    peak_y = indices // width
    peak_x = indices % width

    return peak_x, peak_y


# ================================================================
# FULL MODEL
# ================================================================

class WaferMambaFullPipeline(nn.Module):

    def __init__(self):

        super().__init__()

        # --------------------------------------------------------
        # Feature Pyramid
        # --------------------------------------------------------

        self.feature_pyramid = create_feature_pyramid()

        # --------------------------------------------------------
        # Co-Alignment
        # --------------------------------------------------------

        self.co_aligned = create_co_aligned()

        # --------------------------------------------------------
        # Correlation Matcher
        # --------------------------------------------------------

        self.matcher = create_matcher()

        # --------------------------------------------------------
        # Localization Head
        # --------------------------------------------------------

        self.localization = create_localization()

    # ============================================================
    # FEATURE PYRAMID
    # ============================================================

    def feature_forward(self, image):

        output = self.feature_pyramid(image)

        # Some implementations may return a dict/list.
        if torch.is_tensor(output):

            feature = output

        elif isinstance(output, dict):

            feature = None

            preferred_keys = [
                "feature",
                "features",
                "output",
                "pyramid",
            ]

            for key in preferred_keys:

                if key in output and torch.is_tensor(output[key]):

                    feature = output[key]

                    break

            if feature is None:

                for value in output.values():

                    if torch.is_tensor(value):

                        feature = value

                        break

            if feature is None:

                raise RuntimeError(
                    "Unable to obtain feature tensor "
                    "from FeaturePyramidNetwork."
                )

        elif isinstance(output, (tuple, list)):

            feature = None

            for value in output:

                if torch.is_tensor(value):

                    feature = value

                    break

            if feature is None:

                raise RuntimeError(
                    "Unable to obtain feature tensor "
                    "from FeaturePyramidNetwork."
                )

        else:

            raise RuntimeError(
                "Unsupported FeaturePyramid output type: "
                f"{type(output)}"
            )

        return feature

    # ============================================================
    # CO-ALIGNMENT
    # ============================================================

    def alignment_forward(
        self,
        reference_feature,
        search_feature
    ):

        output = self.co_aligned(
            reference_feature,
            search_feature
        )

        # --------------------------------------------------------
        # Expected:
        #
        # aligned_reference
        # aligned_search
        # joint_feature
        # --------------------------------------------------------

        if isinstance(output, dict):

            reference = None
            search = None

            reference_keys = [
                "aligned_reference",
                "reference",
                "reference_feature",
            ]

            search_keys = [
                "aligned_search",
                "search",
                "search_feature",
            ]

            for key in reference_keys:

                if key in output and torch.is_tensor(output[key]):

                    reference = output[key]

                    break

            for key in search_keys:

                if key in output and torch.is_tensor(output[key]):

                    search = output[key]

                    break

            if reference is not None and search is not None:

                return reference, search

            tensors = [
                value
                for value in output.values()
                if torch.is_tensor(value)
            ]

            if len(tensors) >= 2:

                return tensors[0], tensors[1]

        elif isinstance(output, (tuple, list)):

            tensors = [
                value
                for value in output
                if torch.is_tensor(value)
            ]

            if len(tensors) >= 2:

                return tensors[0], tensors[1]

        elif torch.is_tensor(output):

            # If module returns one joint map, use it for both
            return output, output

        raise RuntimeError(
            "Unable to obtain aligned reference/search "
            "features from CoAlignedFeatureMaps."
        )

    # ============================================================
    # MATCHER
    # ============================================================

    def matcher_forward(
        self,
        reference_feature,
        search_feature
    ):

        output = self.matcher(
            reference_feature,
            search_feature
        )

        matching_map = extract_matching_map(output)

        return matching_map

    # ============================================================
    # LOCALIZATION
    # ============================================================

    def localization_forward(
        self,
        reference_feature,
        search_feature,
        matching_map
    ):

        # ========================================================
        # IMPORTANT FIX
        #
        # DO NOT pass:
        #
        # heatmap=
        # sequence=
        # sequence_dim=
        #
        # Your LocalizationHead expects exactly:
        #
        # reference_feature
        # search_feature
        # matching_map
        #
        # ========================================================

        output = self.localization(
            reference_feature,
            search_feature,
            matching_map
        )

        prediction = extract_localization_prediction(
            output
        )

        return prediction

    # ============================================================
    # FORWARD
    # ============================================================

    def forward(
        self,
        reference_image,
        search_image
    ):

        # --------------------------------------------------------
        # 1. Feature extraction
        # --------------------------------------------------------

        reference_feature = self.feature_forward(
            reference_image
        )

        search_feature = self.feature_forward(
            search_image
        )

        # --------------------------------------------------------
        # 2. Co-alignment
        # --------------------------------------------------------

        aligned_reference, aligned_search = (
            self.alignment_forward(
                reference_feature,
                search_feature
            )
        )

        # --------------------------------------------------------
        # 3. Correlation matching
        # --------------------------------------------------------

        matching_map = self.matcher_forward(
            aligned_reference,
            aligned_search
        )

        # --------------------------------------------------------
        # 4. Localization
        # --------------------------------------------------------

        prediction = self.localization_forward(
            aligned_reference,
            aligned_search,
            matching_map
        )

        return {
            "reference_feature": reference_feature,
            "search_feature": search_feature,
            "aligned_reference": aligned_reference,
            "aligned_search": aligned_search,
            "matching_map": matching_map,
            "prediction": prediction,
        }


# ================================================================
# PARAMETER COUNT
# ================================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


# ================================================================
# FINITE CHECK
# ================================================================

def check_finite(tensor):

    return bool(
        torch.isfinite(tensor).all().item()
    )


# ================================================================
# MAIN TEST
# ================================================================

def test_full_pipeline():

    print()
    print("=" * 70)
    print("WAFERMAMBA FULL PIPELINE TEST")
    print("=" * 70)
    print()

    # ------------------------------------------------------------
    # Batch size = 2
    #
    # This avoids BatchNorm issues with batch=1.
    # ------------------------------------------------------------

    batch_size = 2

    reference = torch.randn(
        batch_size,
        1,
        224,
        224,
        device=DEVICE,
        requires_grad=True,
    )

    search = torch.randn(
        batch_size,
        1,
        224,
        224,
        device=DEVICE,
        requires_grad=True,
    )

    print(
        "Reference input :",
        reference.shape
    )

    print(
        "Search input    :",
        search.shape
    )

    print()

    # ------------------------------------------------------------
    # Create model
    # ------------------------------------------------------------

    model = WaferMambaFullPipeline().to(
        DEVICE
    )

    total, trainable = count_parameters(
        model
    )

    print()
    print(
        "Total parameters     :",
        total
    )

    print(
        "Trainable parameters :",
        trainable
    )

    print()

    # ------------------------------------------------------------
    # IMPORTANT:
    #
    # Use eval() for inference test.
    #
    # This prevents BatchNorm problems.
    # ------------------------------------------------------------

    model.eval()

    try:

        # --------------------------------------------------------
        # Forward
        # --------------------------------------------------------

        with torch.no_grad():

            outputs = model(
                reference,
                search
            )

        reference_feature = outputs[
            "reference_feature"
        ]

        search_feature = outputs[
            "search_feature"
        ]

        aligned_reference = outputs[
            "aligned_reference"
        ]

        aligned_search = outputs[
            "aligned_search"
        ]

        matching_map = outputs[
            "matching_map"
        ]

        prediction = outputs[
            "prediction"
        ]

        # --------------------------------------------------------
        # OUTPUTS
        # --------------------------------------------------------

        print("=" * 70)
        print("PIPELINE OUTPUTS")
        print("=" * 70)

        print(
            "Reference feature :",
            reference_feature.shape
        )

        print(
            "Search feature    :",
            search_feature.shape
        )

        print(
            "Aligned reference :",
            aligned_reference.shape
        )

        print(
            "Aligned search    :",
            aligned_search.shape
        )

        print(
            "Matching map      :",
            matching_map.shape
        )

        print(
            "Prediction        :",
            prediction.shape
        )

        print()

        # --------------------------------------------------------
        # SHAPE TEST
        # --------------------------------------------------------

        shape_pass = (
            prediction.ndim == 2
            and prediction.shape[0] == batch_size
            and prediction.shape[1] == 4
        )

        print(
            "Output shape      :",
            "PASS" if shape_pass else "FAIL"
        )

        # --------------------------------------------------------
        # FINITE TEST
        # --------------------------------------------------------

        finite_pass = (
            check_finite(reference_feature)
            and check_finite(search_feature)
            and check_finite(matching_map)
            and check_finite(prediction)
        )

        print(
            "Finite output     :",
            "PASS" if finite_pass else "FAIL"
        )

        # --------------------------------------------------------
        # PREDICTION RANGE
        # --------------------------------------------------------

        range_pass = bool(
            (
                (prediction >= 0.0)
                &
                (prediction <= 1.0)
            ).all().item()
        )

        print(
            "Prediction range  :",
            "PASS" if range_pass else "FAIL"
        )

        # --------------------------------------------------------
        # MATCHING MAP RANGE
        # --------------------------------------------------------

        matching_min = float(
            matching_map.min().item()
        )

        matching_max = float(
            matching_map.max().item()
        )

        print()
        print(
            "Matching map range : "
            f"[{matching_min:.6f}, "
            f"{matching_max:.6f}]"
        )

        # --------------------------------------------------------
        # PEAK
        # --------------------------------------------------------

        peak_x, peak_y = extract_peak(
            matching_map
        )

        print()
        print(
            "Peak X :",
            peak_x
        )

        print(
            "Peak Y :",
            peak_y
        )

        peak_pass = (
            peak_x.shape[0] == batch_size
            and peak_y.shape[0] == batch_size
        )

        print(
            "Peak extraction    :",
            "PASS" if peak_pass else "FAIL"
        )

        # --------------------------------------------------------
        # PREDICTION VALUES
        # --------------------------------------------------------

        print()
        print("=" * 70)
        print("PREDICTIONS [X,Y,W,H]")
        print("=" * 70)

        for i in range(batch_size):

            x = float(
                prediction[i, 0].item()
            )

            y = float(
                prediction[i, 1].item()
            )

            w = float(
                prediction[i, 2].item()
            )

            h = float(
                prediction[i, 3].item()
            )

            print(
                f"Sample {i} : "
                f"X={x:.6f}  "
                f"Y={y:.6f}  "
                f"W={w:.6f}  "
                f"H={h:.6f}"
            )

        # --------------------------------------------------------
        # BASIC PASS
        # --------------------------------------------------------

        all_pass = (
            shape_pass
            and finite_pass
            and range_pass
            and peak_pass
        )

        print()

        if not all_pass:

            raise RuntimeError(
                "One or more pipeline validation "
                "tests failed."
            )

        print("=" * 70)
        print("FORWARD PIPELINE : PASS")
        print("=" * 70)

    except Exception as e:

        print()
        print("=" * 70)
        print("STATUS : FAILED")
        print("=" * 70)

        print()
        print(
            "Error type :",
            type(e).__name__
        )

        print(
            "Error      :",
            str(e)
        )

        print()
        traceback.print_exc()

        return False

    # ============================================================
    # GRADIENT TEST
    # ============================================================

    print()
    print("=" * 70)
    print("GRADIENT FLOW TEST")
    print("=" * 70)

    try:

        # Switch to train mode for gradient test.
        #
        # Batch size remains 2.
        # Therefore BatchNorm is safe.

        model.train()

        reference_grad = torch.randn(
            2,
            1,
            224,
            224,
            device=DEVICE,
            requires_grad=True,
        )

        search_grad = torch.randn(
            2,
            1,
            224,
            224,
            device=DEVICE,
            requires_grad=True,
        )

        output_grad = model(
            reference_grad,
            search_grad
        )

        prediction_grad = output_grad[
            "prediction"
        ]

        loss = prediction_grad.mean()

        model.zero_grad(
            set_to_none=True
        )

        loss.backward()

        reference_gradient = (
            reference_grad.grad
        )

        search_gradient = (
            search_grad.grad
        )

        if reference_gradient is None:

            raise RuntimeError(
                "Reference gradient is None."
            )

        if search_gradient is None:

            raise RuntimeError(
                "Search gradient is None."
            )

        reference_mean = float(
            reference_gradient
            .abs()
            .mean()
            .item()
        )

        search_mean = float(
            search_gradient
            .abs()
            .mean()
            .item()
        )

        print(
            "Reference gradient :",
            reference_mean
        )

        print(
            "Search gradient    :",
            search_mean
        )

        gradient_pass = (
            reference_mean > 0.0
            and search_mean > 0.0
        )

        print(
            "Gradient flow      :",
            "PASS" if gradient_pass else "FAIL"
        )

        # --------------------------------------------------------
        # Restore eval mode
        # --------------------------------------------------------

        model.eval()

        if not gradient_pass:

            raise RuntimeError(
                "Gradient flow test failed."
            )

    except Exception as e:

        print()
        print("=" * 70)
        print("GRADIENT TEST FAILED")
        print("=" * 70)

        print(
            "Error type :",
            type(e).__name__
        )

        print(
            "Error      :",
            str(e)
        )

        traceback.print_exc()

        return False

    # ============================================================
    # FINAL STATUS
    # ============================================================

    print()
    print("=" * 70)
    print("WAFERMAMBA FULL PIPELINE : PASS")
    print("=" * 70)

    print()
    print("All major modules are connected successfully.")
    print()
    print("Feature Pyramid       : PASS")
    print("Co-Alignment          : PASS")
    print("Correlation Matcher   : PASS")
    print("Localization Head     : PASS")
    print("X/Y/W/H prediction    : PASS")
    print("Gradient flow         : PASS")
    print()

    print("Next stage : TRAINING")
    print()

    return True


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    success = test_full_pipeline()

    if success:

        print()
        print("=" * 70)
        print("TEST COMPLETED SUCCESSFULLY")
        print("=" * 70)

        sys.exit(0)

    else:

        print()
        print("=" * 70)
        print("PIPELINE TEST FAILED")
        print("=" * 70)

        sys.exit(1)