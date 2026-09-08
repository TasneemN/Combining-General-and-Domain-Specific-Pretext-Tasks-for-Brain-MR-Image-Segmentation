import os
import torch
import wandb
import numpy as np

from monai.config import print_config
from torch.backends import cudnn
from testfunction import test
# local imports
from swinunetr import *          # shared encoder + 2 heads
from train import multitask_train                # joint training loop
# optional metrics for val
from load_data import load_multitask_dataloaders # the unified loader builder

print_config()

# -------------------------------------------------
# Environment / perf setup (same style as before)
# -------------------------------------------------
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# Weights & Biases setup
# -------------------------------------------------
cfg = {
    "wandb": {
        "project": "swinunetr_multitask_jointfinal",
        "run_name": "multitask_run_1",
        "mode": "offline",
    }
}

if wandb.run is None:
    wandb.init(
        project=cfg["wandb"]["project"],
        name=cfg["wandb"]["run_name"],
        mode=cfg["wandb"].get("mode", "offline"),
    )

def main():
    """
    Multitask main:
      - builds the shared SwinUNETR multitask model
      - builds dataloaders for both tasks (inpainting + age)
      - runs multitask_train()
      - saves checkpoints into one directory
    """

    # -------------------------
    # output / checkpoint dir
    # -------------------------
    directory_name = "swinunetr_multitask_jointfinal"
    os.makedirs(directory_name, exist_ok=True)

    # -------------------------
    # model: shared encoder, 2 heads
    # keep SwinUNETR defaults for encoder/backbone, just add 2 output decoders
    # -------------------------
    multitask_model = SwinUNETR(
        in_channels=1,
        out_channels_recon=1,  # reconstruction / inpainting head
        out_channels_age=1,    # voxel-wise age head
        use_checkpoint=True,
        spatial_dims=3,
    )

    # DataParallel (like your other scripts)
    multitask_model = torch.nn.DataParallel(multitask_model).to(device)

    # -------------------------
    # optimizer / scheduler
    # -------------------------
    lr = 1e-3
    optimizer = torch.optim.Adam(
        multitask_model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=150,
        gamma=0.8,
    )

    max_epochs = 1000

    # -------------------------
    # dataloaders (BOTH tasks from one function)
    # -------------------------
    dsets = load_multitask_dataloaders(
        full_csv="/home/tasneem4/projects/def-rmsouza/tasneem4/perfectdataset/matched_files1.csv",
        output_dir=directory_name,
    )

    train_loader = dsets["train_loader"]
    val_loader = dsets["val_loader"]
    test_loader = dsets["test_loader"]


    # -------------------------
    # train multitask
    # -------------------------
    multitask_train(
        model=multitask_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        lambda_inpaint=100,
        lambda_age=1.0,
        steps_per_epoch=None,          # defaults to min(len(inpaint), len(age))
        start_epoch=1,
    )

    print("Training complete.")

    # -------------------------
    # optional: post-training eval / visualization
    # -------------------------
    # test(
    #     model=multitask_model,
    #     test_loader_inpaint=test_loader_inpaint,
    #     test_loader_age=test_loader_age,
    #     directory_name=directory_name,
    #     test_csv="/work/souza_lab/tasneem/swinunetr_multitask_joint/test_set.csv",
    #     patch_size=(128, 128, 128),
    #     overlap=0.5,
    # )
    test_csv=os.path.join(directory_name, "test_set.csv")

    test(
    test_loader=test_loader,
    model=multitask_model,
    directory_name=directory_name,
    test_csv=test_csv,
    )

    # You can now iterate over test_loader_inpaint and test_loader_age
    # to compute final PSNR/SSIM for recon and voxel MAE for age, or
    # to dump example nifti predictions.

    print("Multitask training script finished.")


if __name__ == "__main__":
    if wandb.run is None:
        wandb.init(
            project=cfg["wandb"]["project"],
            name=cfg["wandb"]["run_name"],
            mode=cfg["wandb"].get("mode", "offline"),
        )
    print(f"Using device: {device}")
    main()

