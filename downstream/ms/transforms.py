import os
import re
import argparse
import random
import numpy as np
import torch
import wandb
import pandas as pd
import nibabel as nib
import yaml

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from collections import defaultdict
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
from monai.metrics import DiceMetric, SSIMMetric, HausdorffDistanceMetric
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction
from monai.data import CacheDataset, ThreadDataLoader,list_data_collate, list_data_collate as monai_list_data_collate
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, RandSpatialCropd,RandCropByLabelClassesd,
    EnsureTyped, ConcatItemsd, DeleteItemsd, CastToTyped
)
from monai.inferers import sliding_window_inference
from monai.inferers import SlidingWindowInferer
from monai.metrics import DiceMetric, SSIMMetric
from monai.losses import DiceCELoss
from monai.losses import DiceLoss
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction
from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
#######transforms#############
# -----------------------------


# Train
train_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),

    # Scale only image modalities
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),

    # Random patches for training
    RandSpatialCropd(
        keys=["img", "t2f", "seg"],
        roi_size=(128, 128, 128)
    ),

    # Multi-modal input
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),

    # Label safety
    CastToTyped(keys=["seg"], dtype="int64"),
    

    EnsureTyped(keys=["img", "seg"], track_meta=True),
])

# Validation

val_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),
    CastToTyped(keys=["seg"], dtype="int64"),
    EnsureTyped(keys=["img", "seg"], track_meta=True),
])

# Test (no crop; use sliding window inference)
test_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),
    CastToTyped(keys=["seg"], dtype="int64"),
    EnsureTyped(keys=["img", "seg"], track_meta=True),
])
