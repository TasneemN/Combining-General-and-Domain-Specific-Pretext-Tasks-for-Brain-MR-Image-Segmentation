
from monai.transforms import (
    Compose, ToTensord, LoadImaged, ScaleIntensityd, RandSpatialCropd, SpatialPadd
)
from monai.transforms import MapTransform
import torch


class RemapDKTLabelsD(MapTransform):
    def __init__(self, keys):
        super().__init__(keys)

        self.label_values = [
            0,
            1002, 1003, 1005, 1006, 1007, 1008, 1009,
            1010, 1011, 1012, 1013, 1014, 1015, 1016,
            1017, 1018, 1019, 1020, 1021, 1022, 1023,
            1024, 1025, 1026, 1027, 1028, 1029, 1030,
            1031, 1034, 1035,
            2002, 2003, 2005, 2006, 2007, 2008, 2009,
            2010, 2011, 2012, 2013, 2014, 2015, 2016,
            2017, 2018, 2019, 2020, 2021, 2022, 2023,
            2024, 2025, 2026, 2027, 2028, 2029, 2030,
            2031, 2034, 2035,
        ]

        self.mapping = {
            old: new
            for new, old in enumerate(self.label_values)
        }

    def __call__(self, data):
        d = dict(data)

        for key in self.keys:
            x = d[key]

            out = torch.zeros_like(
                x,
                dtype=torch.long,
            )

            for old_value, new_value in self.mapping.items():
                out[x == old_value] = new_value

            d[key] = out

        return d
# Define transformations
train_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale the image to [0, 1]
    RandSpatialCropd(keys=["img", "seg"], roi_size=(128, 128, 128)),
    RemapDKTLabelsD(keys=["seg"]),
    ToTensord(keys=["img", "seg"]),
])

val_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # # Rescale the image to [0, 1]
    RandSpatialCropd(keys=["img", "seg"], roi_size=(128, 128, 128)),
    RemapDKTLabelsD(keys=["seg"]),
    ToTensord(keys=["img", "seg"]),
])

test_transforms = Compose([
    LoadImaged(keys=["img", "seg"], ensure_channel_first=True),  # Load mask as well
    
    ScaleIntensityd(keys=["img"], minv=0.0, maxv=1.0),  # Rescale the image to [0, 1]
    RemapDKTLabelsD(keys=["seg"]),
    ToTensord(keys=["img", "seg"]),                              # Convert all to tensors
])

