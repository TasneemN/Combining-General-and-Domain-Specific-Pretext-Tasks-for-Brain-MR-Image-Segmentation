import os
import csv
import random
import re
from collections import defaultdict
import torch
import wandb
import pandas as pd
import numpy as np
import nibabel as nib

from torch.nn import CrossEntropyLoss
from transforms import *
from transforms import train_transforms, val_transforms, test_transforms
from testfunction import *
from load_data import *
from train import *

from monai.metrics import DiceMetric
from monai.inferers import SlidingWindowInferer
from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    # ---- Run / output dirs ----
    directory_name = "subcorticalmultitask_10_1_bs8_corrected"
    os.makedirs(directory_name, exist_ok=True)
    directory_name = os.path.abspath(directory_name)
    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")
    training_results_dir = os.path.join(directory_name, "training")
    os.makedirs(training_results_dir, exist_ok=True)
    print(f"[checkpoints] Will save here:\n  best: {checkpoint_path}\n  last: {last_model_path}")

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Model (regression) ----
    NUM_CLASSES = 63

    model = SwinUNETR(
        in_channels=1,
        out_channels=NUM_CLASSES,
        use_checkpoint=True,
    ).to(device)


    # Optional multi-GPU
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # ---- Optimizer / Scheduler ----


    optimizer_params = {'lr': 1e-3, 'weight_decay': 1e-4}
    optimizer_class = torch.optim.Adam
    scheduler_class = torch.optim.lr_scheduler.StepLR
    scheduler_params = {'step_size': 120, 'gamma': 0.6}
    max_epochs = 300

    # model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(model, optimizer_class, optimizer_params, scheduler_class, scheduler_params, directory_name)
    # model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
    #     model=model,
    #     optimizer_class=optimizer_class,
    #     optimizer_params=optimizer_params,
    #     scheduler_class=scheduler_class,
    #     scheduler_params=scheduler_params,
    #     directory_name=directory_name,
    #     warm_start_ckpt="/home/tasneem4/pretraining/swinunetr_multitask_jointfinal/best_model.pth",
    #     do_warm_start=True,
    #     head_key_substrings=(
    #         "decoder1",
    #         "decoder2",
    #         "decoder3",
    #         "decoder4",
    #         "decoder5",
    #         "out",
    #     ),
    # )
    model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
    model=model,
    optimizer_class=optimizer_class,
    optimizer_params=optimizer_params,
    scheduler_class=scheduler_class,
    scheduler_params=scheduler_params,
    directory_name=directory_name,
    warm_start_ckpt="/home/tasneem4/pretraining/swinunetr_multitask_jointfinal/best_model.pth",
    do_warm_start=True,
    head_key_substrings=("out.conv.conv",),   # change this if your head keys differ
    )
    print(f"Starting at epoch {start_epoch} with last val loss {last_val_loss:.4f} and best val loss {best_val_loss:.4f}")
    # ---- Data ----
    data_root = "/home/tasneem4/projects/def-rmsouza/tasneem4/SubcorticalParcellations-50-subjects-v1.0.0/HOA-2-SubcorticalParcellations-9fbac5c/"
    matched_csv = os.path.join(data_root, "matched_files.csv")

    #freeze_encoder_train_decoder_only(model)
    #freeze_all_train_head_only(model)
    # IMPORTANT: tell load_data where to WRITE the split CSVs
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name=directory_name,              # <— write train/val/test_set.csv here
        full_data_path=matched_csv,            # <— read your master list from data_root
        test_samples_total=10,
        val_samples_total=10,
        train_samples_total=10,
        cache_rate=1.0,
        num_workers=0,
        batch_size=8,
    )

    # The split CSVs were written into directory_name
    train_csv     = os.path.join(directory_name, "train_set.csv")
    test_csv_path = os.path.join(directory_name, "test_set.csv")

    # ---- Train (SSIMLoss + PSNR inside your train()) ----
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        start_epoch=start_epoch,
    )

    # ---- Quick sanity check ----
    print("Checking a sample batch from test_loader")
    sample_batch = next(iter(test_loader), None)
    if sample_batch:
        print(f"Sample batch keys: {list(sample_batch.keys())}")
    else:
        print("Test loader is empty or not loading data correctly.")

    # ---- Test (SSIMLoss + PSNR) ----
    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv=test_csv_path,
    )

    print("All done.")

if __name__ == "__main__":
    if wandb.run is None:
        wandb.init(project="subcorticalmultitask_10_1_bs8_corrected", settings=wandb.Settings(start_method="offline"))
        wandb.run.name = "x"
    main()
##"/home/tasneem4/projects/def-rmsouza/tasneem4/swinunetr_brain_ageISBI/last_model.pth"
####    warm_start_ckpt="/home/tasneem4/projects/def-rmsouza/tasneem4/inpainting_modelISBI70_3/last_model.pth",