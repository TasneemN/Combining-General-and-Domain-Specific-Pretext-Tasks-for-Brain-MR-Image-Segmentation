from monai.transforms import (
     ToTensord,
    RandSpatialCropd,
    Compose,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    ScaleIntensityd,
    RandRotate90d,
)

# Define transformations
train_transforms = Compose([
    LoadImaged(keys=["img", "age","mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "age","mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "age","mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "age","mask"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "age", "mask"]),
])


val_transforms = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "nonnoisyage", "mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "nonnoisyage", "mask"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "nonnoisyage", "mask"]),
])

test_transforms = Compose([
    LoadImaged(keys=["img", "nonnoisyage", "mask"], ensure_channel_first=True),  
    Orientationd(keys=["img", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    ToTensord(keys=["img", "nonnoisyage", "mask"]),
])