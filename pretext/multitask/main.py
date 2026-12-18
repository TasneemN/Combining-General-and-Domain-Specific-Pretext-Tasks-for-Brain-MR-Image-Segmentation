"""
Multitask pretext task (inpainting + voxel brain age), two-head SwinUNETR
(swinunetr.py). T1w (1 channel) or T1w+FLAIR (2 channels): `modality:` in the
config picks which.

run(cfg, "train")  = build the model and data, then multitask_train(), which
                     resumes from last_model by itself.
run(cfg, "test")   = rebuild the model and the same split, then test().

Differences between the two modalities:
  data loader   T1w: load_multitask_dataloaders_t1w(full_csv=...)
                T1w+FLAIR: load_multitask_dataloaders_groupwise_t1w_flair(Full_Data=...)
                (split by subject group)
  checkpoints   T1w saves best_model.pth / last_model.pth,
                T1w+FLAIR saves best_model.pt / last_model.pt
  test weights  T1w+FLAIR: test() loads best_model.pt by itself.
                T1w: test mode loads <test.weights>_model.pth from the config
                (last = the weights reported in the paper, best = best_model.pth).
"""
import os
import torch
from monai.config import print_config
from torch.backends import cudnn

from swinunetr import *          # shared encoder + 2 heads
from loss import *
from transforms import *
from load_data import *
from train import *
from testfunction import *

print_config()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_loaders(cfg, directory_name):
    """Call the data loader that matches the modality (see load_data.py)."""
    if cfg["modality"] == "t1w":
        dsets = load_multitask_dataloaders_t1w(
            full_csv=cfg["data"]["full_data"],
            output_dir=directory_name,
        )
    else:
        dsets = load_multitask_dataloaders_groupwise_t1w_flair(
            Full_Data=cfg["data"]["full_data"],
            output_dir=directory_name,
        )["multitask"]
    return dsets["train_loader"], dsets["val_loader"], dsets["test_loader"]


def run(cfg, mode):
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)
    modality = cfg["modality"]

    multitask_model = SwinUNETR(
        in_channels=int(cfg["model"]["in_channels"]),
        out_channels_recon=int(cfg["model"]["out_channels_recon"]),  # reconstruction / inpainting head
        out_channels_age=int(cfg["model"]["out_channels_age"]),      # voxel-wise age head
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
        spatial_dims=int(cfg["model"]["spatial_dims"]),
    )
    multitask_model = torch.nn.DataParallel(multitask_model).to(device)

    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(multitask_model.parameters(), lr=lr, weight_decay=float(cfg["optimizer"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(cfg["scheduler"]["step_size"]), gamma=float(cfg["scheduler"]["gamma"])
    )
    max_epochs = int(cfg["run"]["max_epochs"])

    train_loader, val_loader, test_loader = get_loaders(cfg, directory_name)

    if mode == "train":
        multitask_train = multitask_train_t1w if modality == "t1w" else multitask_train_t1w_flair
        multitask_train(
            model=multitask_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            max_epochs=max_epochs,
            directory_name=directory_name,
            lambda_inpaint=float(cfg["training"]["lambda_inpaint"]),
            lambda_age=float(cfg["training"]["lambda_age"]),
            steps_per_epoch=cfg["training"].get("steps_per_epoch", None),  # None = min(len(inpaint), len(age))
            start_epoch=int(cfg["training"].get("start_epoch", 1)),
        )


    elif mode == "test":
        test_csv = os.path.join(directory_name, "test_set.csv")
        if modality == "t1w":
            ckpt_path = os.path.join(directory_name, "best_model.pth")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            get_core_t1w(multitask_model).load_state_dict(ckpt["state_dict"])
            print(f"[test] loaded {ckpt_path}")
            test = test_t1w
        else:
            test = test_t1w_flair       # loads best_model.pt by itself
        test(
            test_loader=test_loader,
            model=multitask_model,
            directory_name=directory_name,
            test_csv=test_csv,
        )
        print("Testing complete.")