from monai.transforms import (
     ToTensord,
    RandSpatialCropd,
    Compose,
    LoadImaged,
    Orientationd,
    ScaleIntensityd,
    RandRotate90d,
    ConcatItemsd,
)

# Define transformations
train_transforms = Compose([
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


val_transforms = Compose([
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

test_transforms = Compose([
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