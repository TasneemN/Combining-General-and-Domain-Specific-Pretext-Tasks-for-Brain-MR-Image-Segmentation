import monai
import torch
import wandb
import os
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

# Initialize WandB
if wandb.run is None:
    wandb.init(
        project="swinunetrinpaintingISBI70_3",
        #project="swinunetrinpaintingperc",
        settings=wandb.Settings(start_method="fork", _service_wait=300)
    )
    wandb.run.name = 'x'

def main():
    """
    Main function to initialize the model, load data, and run training and testing phases.
    """
    directory_name = "inpainting_modelISBI70_3"
    #directory_name = "inpainting_modelperc"
    output_dir = "/work/souza_lab/tasneem/perfectdataset/"
    os.makedirs(directory_name, exist_ok=True)

    # Initialize model
    model = SwinUNETR(
        img_size=(128, 128, 128),
        in_channels=1,
        out_channels=1,
        use_checkpoint=True,
    )
    model = torch.nn.DataParallel(model).to(device)

    # Initialize optimizer and scheduler
    #lr = 1e-1
    lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=70, gamma=0.8)
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.6)
    max_epochs = 1000

    # Load the last model checkpoint
    model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
        model, optimizer, scheduler, directory_name
    )

    # Load datasets and data loaders
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name=directory_name,
        output_dir=output_dir
    )

    # Training phase
    train_csv = os.path.join(directory_name, "train_set.csv")
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        start_epoch=start_epoch
    )

    # Testing phase
    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv="/work/souza_lab/tasneem/perfectdataset/test.csv"
    )
    print("Training and testing complete.")

if __name__ == "__main__":
    print(f"Using device: {device}")
    main()
