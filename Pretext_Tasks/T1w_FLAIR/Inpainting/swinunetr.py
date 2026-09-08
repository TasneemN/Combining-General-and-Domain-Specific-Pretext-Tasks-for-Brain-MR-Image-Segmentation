import monai
import torch
import wandb
import os
os.environ["TORCH_HOME"] = "/home/tasneem4/TumorSegmentation/checkpoints"
import pandas as pd
import numpy as np
import nibabel as nib
import re
from sklearn.model_selection import train_test_split

from monai.config import print_config
from monai.networks.nets import SwinUNETR
from monai.metrics import SSIMMetric

from transforms import *

from load_data import *
from loss import *
from train import *
from testfunction import *

import matplotlib.pyplot as plt
print_config()

# Set environment variables
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['TORCH_USE_CUDA_DSA'] = '1'
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import monai
import torch
import wandb
import os
import numpy as np
from monai.config import print_config
from monai.networks.nets import SwinUNETR

from transforms import *

from load_data import *
from loss import *
from train import train
from testfunction import test

print_config()

# Set environment variables
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Init WandB once ----
if wandb.run is None:
    wandb.init(
        project="inpainting_modelISBI70_3TF",
        settings=wandb.Settings(start_method="fork", _service_wait=300),
    )
    wandb.run.name = "inpainting_modelISBI70_3TF"


def main():
    """
    Main function to initialize the model, load data, and run training and testing phases.
    """

    # === Paths and dirs ===
    directory_name = "/work/souza_lab/tasneem/inpainting_modelISBI70_3TF"
    output_dir = directory_name  # same dir for splits, logs, etc.
    os.makedirs(directory_name, exist_ok=True)

    Full_Data = "/work/souza_lab/tasneem/CNS_SKULLSTRIPPEDFT/matched_files_CNS.csv"

    # === Model: 2-channel in, 2-channel out (T1 + FLAIR) ===
    model = SwinUNETR(
        img_size=(128, 128, 128),
        in_channels=2,   # [T1, FLAIR]
        out_channels=2,  # [T1, FLAIR]
        use_checkpoint=True,
    )
    model = torch.nn.DataParallel(model).to(device)

    # === Optimizer & Scheduler ===
    lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=70, gamma=0.8)
    max_epochs = 1000

    # === Load datasets & loaders (this also writes train/val/test CSVs into output_dir) ===
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        output_dir=output_dir,
        csv_path=Full_Data,
    )

    # train_set.csv should have been saved by load_data into output_dir
    train_csv = os.path.join(output_dir, "train_set.csv")

    # === Training ===
    # train() already:
    #  - checks for last_model.pt inside directory_name
    #  - resumes from it if present
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        start_epoch=1,   # train() will override this if last_model.pt exists
    )

    # === Testing ===
    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv=os.path.join(output_dir, "test_set.csv"),
    )

    print("Training and testing complete.")


if __name__ == "__main__":
    print(f"Using device: {device}")
    main()

