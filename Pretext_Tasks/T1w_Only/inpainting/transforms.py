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

# Define transformations
train_transforms = Compose([
    LoadImaged(keys=["img", "groundtruth", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "groundtruth", "mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "groundtruth", "mask"], roi_size=(128, 128, 128)),
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])



val_transforms = Compose([
    LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandRotate90d(keys=["img", "groundtruth","mask"], prob=0.5),
    RandSpatialCropd(keys=["img", "groundtruth","mask"], roi_size=(128, 128, 128)),
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied),
    ToTensord(keys=["img", "groundtruth","mask"]),
])



test_transforms = Compose([
    LoadImaged(keys=["img", "groundtruth","mask"], ensure_channel_first=True),  
    ScaleIntensityd(keys=["img", "groundtruth"], minv=0.0, maxv=1.0),  # Rescale both image and groundtruth to [0, 1]
    RandCoarseDropoutd(keys=["img"], holes=12, spatial_size=(32, 32, 32), fill_value=0, prob=1.0),  # Ensure the transform is always applied
    ToTensord(keys=["img", "groundtruth","mask"]),
])

# Set random seed for reproducibility
test_transforms.transforms[2].set_random_state(seed=48)  # RandCoarseDropoutd

