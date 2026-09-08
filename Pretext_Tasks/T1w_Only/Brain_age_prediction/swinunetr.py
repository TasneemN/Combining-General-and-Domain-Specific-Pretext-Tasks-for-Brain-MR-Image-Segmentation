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

from transforms import *
from plot_age_distribution import *
from load_data import *
from loss import *
from train import *
from testfunction import *
from testfunction import test

import matplotlib.pyplot as plt
print_config()
# Set the PYTORCH_CUDA_ALLOC_CONF to avoid memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


# Set CUDA launch blocking to help with debugging
torch.backends.cudnn.benchmark = True
#CUDA_LAUNCH_BLOCKING = 1
os.environ['TORCH_USE_CUDA_DSA'] = '1'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set up Weights & Biases
if wandb.run is None:
    #wandb.init(project="swinunetr_brain_age5", settings=wandb.Settings(start_method="fork", _service_wait=300))
    wandb.init(project="swinunetr_brain_ageISBI", settings=wandb.Settings(start_method="fork", _service_wait=300))
    wandb.run.name = 'x'
def main():
    
    """
    Main function to initialize the model, load data, and run training and testing phases.

    Returns:
        None
    """
    # Specify the name of the directory to save models and logs
    #directory_name = "swinunetr_brain_age5"
    directory_name = "swinunetr_brain_ageISBI"
    os.makedirs(directory_name, exist_ok=True)

    # Initialize your model
    model = SwinUNETR(
        img_size=(128, 128, 128),
        in_channels=1,
        out_channels=1,
        use_checkpoint=True,
    )

    # Use DataParallel if multiple GPUs are available
    model = torch.nn.DataParallel(model).to(device)

    # Initialize optimizer and scheduler
    lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=150, gamma=0.6) # original brain age 3
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=70, gamma=0.6) #brain age 4
    max_epochs = 1000

    # Load the last model weights (if available)
    model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(model, optimizer, scheduler, directory_name)

   # Call the load_data function to create datasets and dataloaders
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(test_set_path="/work/souza_lab/tasneem/perfectdataset/test.csv")

    # Start training
    train(train_loader, val_loader, model, optimizer, scheduler, max_epochs, directory_name, start_epoch=start_epoch)
     # Test the trained model
    test(test_loader, model, directory_name, "/work/souza_lab/tasneem/perfectdataset/test.csv")
    print("Training and testing complete.")
if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Using CPU.")
    
    main()
