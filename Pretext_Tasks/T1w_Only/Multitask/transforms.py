from monai.transforms import (
    Compose, LoadImaged, Orientationd, ScaleIntensityd,
    RandRotate90d, RandSpatialCropd, RandCoarseDropoutd,
    CopyItemsd, ToTensord
)

train_transforms_multitask = Compose([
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


val_transforms_multitask = Compose([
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

test_transforms_multitask = Compose([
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