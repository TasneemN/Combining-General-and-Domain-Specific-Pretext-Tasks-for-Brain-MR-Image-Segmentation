# transforms.py for multitask, both modalities in one file.
# The first part is the T1w version and the second the T1w+FLAIR version.
# Names end in _t1w or _t1w_flair; main.py calls the version that matches
# `modality:` in the config.


from monai.transforms import (
    Compose, LoadImaged, Orientationd, ScaleIntensityd,
    RandRotate90d, RandSpatialCropd, RandCoarseDropoutd,
    CopyItemsd, ToTensord
)
from monai.transforms import (
    Compose,
    LoadImaged,
    Orientationd,
    ScaleIntensityd,
    RandRotate90d,
    RandSpatialCropd,
    CopyItemsd,
    RandCoarseDropoutd,
    DeleteItemsd,
    ToTensord,
)


# ======================================================================
# T1w
# ======================================================================
train_transforms_multitask_t1w = Compose([
    LoadImaged(keys=["img", "age", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "age", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),

    RandRotate90d(keys=["img", "age", "mask"], prob=0.5),

    RandSpatialCropd(
        keys=["img", "age", "mask"],
        roi_size=(128, 128, 128),
        random_size=False,
    ),

    # clean image target for inpainting
    CopyItemsd(keys=["img"], names=["groundtruth"]),

    # use brain mask as age-loss mask
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    # same coarse dropout applied to image and age_loss_mask
    # img becomes masked input
    # age_loss_mask becomes 0 in the same missing regions
    RandCoarseDropoutd(
        keys=["img", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    ToTensord(keys=["img", "age", "groundtruth", "mask", "age_loss_mask"]),
])


val_transforms_multitask_t1w = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),

    RandSpatialCropd(
        keys=["img", "nonnoisyage", "mask"],
        roi_size=(128, 128, 128),
        random_size=False,
    ),

    CopyItemsd(keys=["img"], names=["groundtruth"]),
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["img", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    ToTensord(keys=["img", "nonnoisyage", "groundtruth", "mask", "age_loss_mask"]),
])

test_transforms_multitask_t1w = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),

    CopyItemsd(keys=["img"], names=["groundtruth"]),
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["img", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    ToTensord(keys=["img", "nonnoisyage", "groundtruth", "mask", "age_loss_mask"]),
])


# ======================================================================
# T1w+FLAIR
# ======================================================================
# from monai.transforms import (
#     Compose,
#     LoadImaged,
#     Orientationd,
#     ScaleIntensityd,
#     RandRotate90d,
#     RandSpatialCropd,
#     CopyItemsd,
#     RandCoarseDropoutd,
#     DeleteItemsd,
#     ToTensord,
# )

# roi = (128, 128, 128)

# # -------------------------
# # TRAIN (uses "age")
# # Output keys (recommended):
# #   t1w_gt, t2f_gt   -> clean inputs / GT for inpainting
# #   t1w_inp, t2f_inp -> corrupted inputs for inpainting
# #   age, mask
# # -------------------------
# train_transforms = Compose([
#     LoadImaged(keys=["t1w", "t2f", "age", "mask"], ensure_channel_first=True),
#     Orientationd(keys=["t1w", "t2f", "age", "mask"], axcodes="RAS"),
#     ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

#     RandRotate90d(keys=["t1w", "t2f", "age", "mask"], prob=0.5),
#     RandSpatialCropd(keys=["t1w", "t2f", "age", "mask"], roi_size=roi),

#     # Create clean GT copies (after crop)
#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),

#     # Create corrupted inpainting inputs
#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),
#     RandCoarseDropoutd(
#         keys=["t1w_inp", "t2f_inp"],
#         holes=12,
#         spatial_size=(32, 32, 32),
#         fill_value=0,
#         prob=1.0,
#     ),

#     # Drop redundant originals so t1w != t1w_gt confusion is gone
#     DeleteItemsd(keys=["t1w", "t2f"]),

#     ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "age", "mask"]),
# ])


# # -------------------------
# # VAL (uses "nonnoisyage")
# # -------------------------
# val_transforms = Compose([
#     LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
#     Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
#     ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

#     RandRotate90d(keys=["t1w", "t2f", "nonnoisyage", "mask"], prob=0.5),
#     RandSpatialCropd(keys=["t1w", "t2f", "nonnoisyage", "mask"], roi_size=roi),

#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),
#     RandCoarseDropoutd(
#         keys=["t1w_inp", "t2f_inp"],
#         holes=12,
#         spatial_size=(32, 32, 32),
#         fill_value=0,
#         prob=1.0,
#     ),

#     DeleteItemsd(keys=["t1w", "t2f"]),

#     ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask"]),
# ])


# # -------------------------
# # TEST (deterministic: no rotate/crop by default)
# # -------------------------
# test_transforms = Compose([
#     LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
#     Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
#     ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
#     CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),
#     RandCoarseDropoutd(
#         keys=["t1w_inp", "t2f_inp"],
#         holes=12,
#         spatial_size=(32, 32, 32),
#         fill_value=0,
#         prob=1.0,
#     ),

#     DeleteItemsd(keys=["t1w", "t2f"]),

#     ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask"]),
# ])

roi_t1w_flair = (128, 128, 128)

# -------------------------
# TRAIN (uses "age")
# Output keys (recommended):
#   t1w_gt, t2f_gt   -> clean inputs / GT for inpainting
#   t1w_inp, t2f_inp -> corrupted inputs for inpainting
#   age, mask
# -------------------------
train_transforms_t1w_flair = Compose([
    LoadImaged(keys=["t1w", "t2f", "age", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "age", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

    RandRotate90d(keys=["t1w", "t2f", "age", "mask"], prob=0.5),
    RandSpatialCropd(keys=["t1w", "t2f", "age", "mask"], roi_size=roi_t1w_flair),

    # Create clean GT copies (after crop)
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),

    # Create corrupted inpainting inputs
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    # Drop redundant originals so t1w != t1w_gt confusion is gone
    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "age", "mask", "age_loss_mask"]),
])


# -------------------------
# VAL (uses "nonnoisyage")
# -------------------------
val_transforms_t1w_flair = Compose([
    LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

    RandRotate90d(keys=["t1w", "t2f", "nonnoisyage", "mask"], prob=0.5),
    RandSpatialCropd(keys=["t1w", "t2f", "nonnoisyage", "mask"], roi_size=roi_t1w_flair),

    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask", "age_loss_mask"]),
])


# -------------------------
# TEST (deterministic: no rotate/crop by default)
# -------------------------
test_transforms_t1w_flair = Compose([
    LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask", "age_loss_mask"]),
])
