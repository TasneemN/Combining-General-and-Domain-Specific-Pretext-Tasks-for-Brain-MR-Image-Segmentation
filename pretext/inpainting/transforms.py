# transforms.py for inpainting, both modalities in one file.
# The first part is the T1w version and the second the T1w+FLAIR version.
# Names end in _t1w or _t1w_flair; main.py calls the version that matches
# `modality:` in the config.


from monai.transforms import (
     ToTensord,
    RandSpatialCropd,
    Compose,
    LoadImaged,
    ScaleIntensityd,
    RandRotate90d,
    RandCoarseDropoutd,
)
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, RandRotate90d, 
    RandSpatialCropd, RandCoarseDropoutd, ToTensord
)
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, RandRotate90d,
    RandSpatialCropd, RandCoarseDropoutd, ToTensord,
    ConcatItemsd, CopyItemsd
)


# ======================================================================
# T1w
# ======================================================================
# Define transformations

train_transforms_t1w = Compose([
    LoadImaged(keys=["img", "groundtruth", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "groundtruth", "mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "groundtruth", "mask"], roi_size=(128, 128, 128)),
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])



val_transforms_t1w = Compose([
    LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "groundtruth","mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "groundtruth","mask"], roi_size=(128, 128, 128)),
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied),
    ToTensord(keys=["img", "groundtruth","mask"]),
])



test_transforms_t1w = Compose([
    LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),  
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied
    ToTensord(keys=["img", "groundtruth","mask"]),
])

# Set random seed for reproducibility
test_transforms_t1w.transforms[2].set_random_state(seed=48)  # RandCoarseDropoutd


# ======================================================================
# T1w+FLAIR
# ======================================================================
# from monai.transforms import (
#      ToTensord,
#     RandSpatialCropd,
#     Compose,
#     LoadImaged,
#     ScaleIntensityd,
#     RandRotate90d,
#     RandCoarseDropoutd,
# )
# from monai.transforms import (
#     Compose, LoadImaged, ScaleIntensityd, RandRotate90d, 
#     RandSpatialCropd, RandCoarseDropoutd, ToTensord
# )

# # Define transformations
# train_transforms = Compose([
#     LoadImaged(keys=["img", "groundtruth", "mask"], ensure_channel_first=True),
#     ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
#     RandRotate90d(keys=["img", "groundtruth", "mask"], prob=0.5),
#     RandSpatialCropd(keys=["img", "groundtruth", "mask"], roi_size=(128, 128, 128)),
#     RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),
#     ToTensord(keys=["img", "groundtruth", "mask"]),
# ])


# val_transforms = Compose([
#     LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),
#     ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
#     RandRotate90d(keys=["img", "groundtruth","mask"], prob=0.5),
#     RandSpatialCropd(keys=["img", "groundtruth","mask"], roi_size=(128, 128, 128)),
#     RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied),
#     ToTensord(keys=["img", "groundtruth","mask"]),
# ])



# test_transforms = Compose([
#     LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),  
#     ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
#     RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied
#     ToTensord(keys=["img", "groundtruth","mask"]),
# ])

# # Set random seed for reproducibility
# test_transforms.transforms[2].set_random_state(seed=48)  # RandCoarseDropoutd

# TRAIN

train_transforms_t1w_flair = Compose([
    # 1) Load T1, FLAIR, mask
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),

    # 2) Intensity scaling on both modalities
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),

    # 3) Shared spatial augmentations
    RandRotate90d(keys=["t1", "flair", "mask"], prob=0.5),
    RandSpatialCropd(keys=["t1", "flair", "mask"], roi_size=(128, 128, 128)),

    # 4) Build 2-channel image [2, H, W, D]
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),

    # 5) Ground truth = clean copy of img (before masking)
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),

    # 6) Masked input: apply dropout ONLY to img
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    # 7) To tensor
    ToTensord(keys=["img", "groundtruth", "mask"]),
])

# VAL
val_transforms_t1w_flair = Compose([
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),
    RandRotate90d(keys=["t1", "flair", "mask"], prob=0.5),
    RandSpatialCropd(keys=["t1", "flair", "mask"], roi_size=(128, 128, 128)),
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])

# TEST (no rotation/crop unless you want them)
test_transforms_t1w_flair = Compose([
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])
