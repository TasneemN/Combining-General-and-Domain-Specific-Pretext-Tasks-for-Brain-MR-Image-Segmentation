"""
Inpainting pretext task.
T1w (1 channel) or T1w+FLAIR (2 channels): `modality:` in the config picks which.

run(cfg, "train")  = build the model and data, resume if possible, train().
run(cfg, "test")   = rebuild the model and the same split, then test(), which
                     loads <directory_name>/best_model.pt by itself.

Differences between the two modalities:
  data loader   T1w: load_data_t1w(directory_name, output_dir, full_data_path)
                T1w+FLAIR: load_data_t1w_flair(output_dir, csv_path)
  resume        T1w: load_last_model() before train()
                T1w+FLAIR: train() resumes from last_model.pt by itself
  test csv      T1w: data.test_csv from the config
                T1w+FLAIR: <output_dir>/test_set.csv
"""
import os
import torch
from monai.config import print_config
from monai.networks.nets import SwinUNETR
from monai.metrics import SSIMMetric

from transforms import *
from load_data import *
from loss import *
from train import *
from testfunction import *

print_config()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data(cfg, directory_name, output_dir):
    """Call the data loader that matches the modality (see load_data.py)."""
    if cfg["modality"] == "t1w":
        return load_data_t1w(
            directory_name=directory_name, output_dir=output_dir, full_data_path=cfg["data"]["full_data"]
        )
    else:
        return load_data_t1w_flair(output_dir=output_dir, csv_path=cfg["data"]["full_data"])


def run(cfg, mode):
    modality = cfg["modality"]
    directory_name = cfg["run"]["directory_name"]
    output_dir = cfg["run"].get("output_dir") or directory_name   # where load_data saves the split CSVs
    os.makedirs(directory_name, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if modality == "t1w":
        # The T1w train.py stores val_loss / best_val_loss as MONAI MetaTensors
        # inside the checkpoint. PyTorch 2.6+ refuses to torch.load that by
        # default (weights_only=True), so test() and resuming would stop with an
        # UnpicklingError. This restores the older PyTorch loading behaviour for
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    # img_size=(128,128,128) removed: MONAI 1.5 no longer accepts it
    # (it was not used to build the network).
    model = SwinUNETR(
        in_channels=int(cfg["model"]["in_channels"]),
        out_channels=int(cfg["model"]["out_channels"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
    )
    model = torch.nn.DataParallel(model).to(device)

    lr = float(cfg["optimizer"]["lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(cfg["optimizer"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(cfg["scheduler"]["step_size"]), gamma=float(cfg["scheduler"]["gamma"])
    )
    max_epochs = int(cfg["run"]["max_epochs"])

    if modality == "t1w":
        test_csv = cfg["data"]["test_csv"]
        train_csv = os.path.join(directory_name, "train_set.csv")
    else:
        test_csv = os.path.join(output_dir, "test_set.csv")
        train_csv = os.path.join(output_dir, "train_set.csv")

    if mode == "train":
        start_epoch = int(cfg.get("training", {}).get("start_epoch", 1))
        if modality == "t1w":
            model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model_t1w(
                model, optimizer, scheduler, directory_name
            )
        ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = get_data(cfg, directory_name, output_dir)
        train = train_t1w if modality == "t1w" else train_t1w_flair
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

    elif mode == "test":
        ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = get_data(cfg, directory_name, output_dir)
        test = test_t1w if modality == "t1w" else test_t1w_flair
        test(
            test_loader=test_loader,
            model=model,
            directory_name=directory_name,
            test_csv=test_csv,
        )
        print("Testing complete.")
