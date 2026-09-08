
from monai.transforms import (
    Compose, ToTensord, LoadImaged, ScaleIntensityd, RandSpatialCropd, SpatialPadd
)

# Define transformations
train_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale the image to [0, 1]
    #SpatialPadd(keys=["img", "seg"], spatial_size=(128, 128, 128)),
    RandSpatialCropd(keys=["img", "seg"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "seg"]),
])

val_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # # Rescale the image to [0, 1]
    #SpatialPadd(keys=["img", "seg"], spatial_size=(128, 128, 128)),
    RandSpatialCropd(keys=["img", "seg"], roi_size=(128, 128, 128)),
    ToTensord(keys=["img", "seg"]),
])

test_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),  # Load mask as well
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale the image to [0, 1]
    ToTensord(keys=["img", "seg"]),                              # Convert all to tensors
])

