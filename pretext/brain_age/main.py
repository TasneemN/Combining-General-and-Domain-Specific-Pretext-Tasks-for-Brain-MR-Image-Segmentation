"""
Brain age prediction (voxel-wise) pretext task.
T1w (1 channel) or T1w+FLAIR (2 channels): `modality:` in the config picks which.
The model is chosen by `model.name` (swinunetr / unet / unetr).

run(cfg, "train")  = build the model and data, resume if possible, train().
run(cfg, "test")   = rebuild the model and the same split, then test(), which
                     loads <directory_name>/best_model.pt by itself.
"""
import os
import torch
from monai.config import print_config
from monai.networks.nets import SwinUNETR, UNet, UNETR

from transforms import *
from plot_age_distribution import *
from load_data import *
from loss import *
from train import *
from testfunction import *
from testfunction import test

print_config()
# Set the PYTORCH_CUDA_ALLOC_CONF to avoid memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.benchmark = True
os.environ['TORCH_USE_CUDA_DSA'] = '1'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(cfg):
    m = cfg["model"]
    if m["name"] == "swinunetr":           # from swinunetr.py (T1w) / main_swinunetr (T1w+FLAIR)
        # img_size=(128,128,128) left out: MONAI 1.5 no longer accepts it and it
        # was not used to build the network.
        return SwinUNETR(
            in_channels=int(m["in_channels"]),
            out_channels=int(m["out_channels"]),
            use_checkpoint=bool(m["use_checkpoint"]),
        )
    if m["name"] == "unet":                # from unet.py
        return UNet(
            spatial_dims=3,
            in_channels=int(m["in_channels"]),
            out_channels=int(m["out_channels"]),
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
        )
    if m["name"] == "unetr":               # from unetr.py
        return UNETR(
            spatial_dims=3,
            in_channels=int(m["in_channels"]),
            out_channels=int(m["out_channels"]),
            img_size=(128, 128, 128),
        )
    raise ValueError("model.name must be swinunetr, unet or unetr")


def get_data(cfg, directory_name):
    """Call the data loader that matches the modality (see load_data.py)."""
    if cfg["modality"] == "t1w":
        return load_data_t1w(test_set_path=cfg["data"]["test_csv"], full_data_path=cfg["data"]["full_data"])
    else:
        return load_data_t1w_flair(directory_name, cfg["data"]["full_data"])


def run(cfg, mode):
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)

    model = build_model(cfg)
    model = torch.nn.DataParallel(model).to(device)

    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(cfg["optimizer"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(cfg["scheduler"]["step_size"]), gamma=float(cfg["scheduler"]["gamma"])
    )
    max_epochs = int(cfg["run"]["max_epochs"])
    modality = cfg["modality"]
    if modality == "t1w":
        test_csv = cfg["data"]["test_csv"]
    else:
        test_csv = os.path.join(directory_name, "test_set.csv")

    if mode == "train":
        # Load the last model weights (if available) -> resume
        model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
            model, optimizer, scheduler, directory_name
        )
        ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = get_data(cfg, directory_name)
        train(train_loader, val_loader, model, optimizer, scheduler, max_epochs, directory_name,
              start_epoch=start_epoch, modality=modality)

    elif mode == "test":
        ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = get_data(cfg, directory_name)
        test(test_loader, model, directory_name, test_csv, modality=modality)
        print("Testing complete.")
