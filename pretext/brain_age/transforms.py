# Transforms for brain age, both modalities.
# Names end in _t1w or _t1w_flair; load_data.py uses the set that matches the
# modality in the config.
from monai.transforms import (
    ToTensord,
    RandSpatialCropd,
    Compose,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    ScaleIntensityd,
    RandRotate90d,
    ConcatItemsd,
)


# ======================================================================
# T1w
# ======================================================================
train_transforms_t1w = Compose([
    LoadImaged(keys=["img", "age","mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "age","mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "age","mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "age","mask"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "age", "mask"]),
])


val_transforms_t1w = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "nonnoisyage", "mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "nonnoisyage", "mask"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "nonnoisyage", "mask"]),
])

test_transforms_t1w = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),  
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    ToTensord(keys=["img", "nonnoisyage", "mask"]),
])


# ======================================================================
# T1w+FLAIR
# ======================================================================
train_transforms_t1w_flair = Compose([
    LoadImaged(keys=["img", "flair", "noisyage","mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "flair", "noisyage","mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img", "flair"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "flair", "noisyage","mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "flair", "noisyage","mask"], roi_size=(128, 128, 128)),
    # Combine T1 and FLAIR into a single multi-channel image
    ConcatItemsd(
        keys=["img", "flair"],
        name="multimodal_img",   # final key your model will use
        dim=0         # concat along channel dimension
    ),

    ToTensord(keys=["multimodal_img", "noisyage", "mask"]),
])


val_transforms_t1w_flair = Compose([
    LoadImaged(keys=["img", "flair", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "flair", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img", "flair"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "flair", "nonnoisyage", "mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "flair", "nonnoisyage", "mask"], roi_size=(128, 128, 128)),
    # Combine T1 and FLAIR into a single multi-channel image
    ConcatItemsd(
        keys=["img", "flair"],
        name="multimodal_img",   # final key your model will use
        dim=0         # concat along channel dimension
    ),

    ToTensord(keys=["multimodal_img","nonnoisyage", "mask"]),
])

test_transforms_t1w_flair = Compose([
    LoadImaged(keys=["img", "flair", "nonnoisyage", "mask"], ensure_channel_first=True),  
    Orientationd(keys=["img", "flair", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img", "flair"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    # Combine T1 and FLAIR into a single multi-channel image
    ConcatItemsd(
        keys=["img", "flair"],
        name="multimodal_img",   # final key your model will use
        dim=0         # concat along channel dimension
    ),

    ToTensord(keys=["multimodal_img","nonnoisyage", "mask"]),
])
