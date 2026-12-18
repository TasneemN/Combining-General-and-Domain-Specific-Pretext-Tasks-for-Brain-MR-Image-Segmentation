"""
MS lesion segmentation (MSLesSeg), T1w + FLAIR.

config.yaml in this folder gives what changes between runs: run name, data
CSV, training-set size, pretrained checkpoint, which layers are trained and
which are reinitialized. The fixed settings are in SETTINGS below.

run(cfg, "train") = build the model, warm start or resume, then train().
run(cfg, "test")  = rebuild the model and the same split, then test(), which
                    loads <run folder>/best_model.pth by itself.
"""
import os
import torch
import wandb

from transforms import *
from load_data import *
from train import *
from testfunction import *

from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fixed settings
SETTINGS = {
    "max_epochs": 300,
    "num_classes": 2,
    "model": {"in_channels": 2, "use_checkpoint": True, "multi_gpu": True},
    "optimizer": {"name": "Adam", "lr": 1e-3, "weight_decay": 1e-4},
    "scheduler": {"name": "StepLR", "step_size": 120, "gamma": 0.6},
    "test_samples_per_group": 15,
    "val_samples_per_group": 20,
    "batch_size": 2,
    "num_workers": 0,
    "cache_rate": 1.0,
}


# -----------------------------
# Factory helpers
# -----------------------------
def make_optimizer(model, cfg_opt: dict):
    name = cfg_opt.get("name", "Adam")
    lr = float(cfg_opt.get("lr", 1e-3))
    wd = float(cfg_opt.get("weight_decay", 0.0))

    if name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")


def make_scheduler(optimizer, cfg_sch: dict):
    name = cfg_sch.get("name", "StepLR")
    if name.lower() == "steplr":
        step_size = int(cfg_sch.get("step_size", 120))
        gamma = float(cfg_sch.get("gamma", 0.6))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif name.lower() == "cosineannealinglr":
        tmax = int(cfg_sch.get("t_max", 300))
        eta_min = float(cfg_sch.get("eta_min", 0.0))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tmax, eta_min=eta_min)
    else:
        raise ValueError(f"Unsupported scheduler: {name}")


def run(cfg, mode):
    S = SETTINGS
    # ---- W&B ----
    if cfg.get("wandb", True) and wandb.run is None:
        wandb.init(
            project=cfg["run_name"],
            name="x",
            mode="offline",
            config={**S, **cfg},
            settings=wandb.Settings(start_method="offline"),
        )

    # ---- directory/run paths ----
    directory_name = cfg["run_name"]
    os.makedirs(directory_name, exist_ok=True)
    directory_name = os.path.abspath(directory_name)

    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")
    training_results_dir = os.path.join(directory_name, "training")
    os.makedirs(training_results_dir, exist_ok=True)
    print(f"[checkpoints] Will save here:\n  best: {checkpoint_path}\n  last: {last_model_path}")

    # ---- model ----
    num_classes = int(S["num_classes"])
    in_channels = int(S["model"]["in_channels"])
    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=num_classes,
        use_checkpoint=bool(S["model"]["use_checkpoint"]),
    ).to(device)

    # Multi-GPU
    if bool(S["model"]["multi_gpu"]) and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    if mode == "train":
        # ---- optimizer / scheduler ----
        optimizer = make_optimizer(model, S["optimizer"])
        scheduler = make_scheduler(optimizer, S["scheduler"])
        max_epochs = int(S["max_epochs"])
        print("LR type:", type(S["optimizer"]["lr"]), S["optimizer"]["lr"])

        # ---- warm start / resume ----
        opt_params = dict(S["optimizer"])
        opt_params.pop("name", None)
        opt_params["lr"] = float(opt_params["lr"])
        opt_params["weight_decay"] = float(opt_params.get("weight_decay", 0.0))

        sch_params = dict(S["scheduler"])
        sch_params.pop("name", None)
        sch_params["step_size"] = int(sch_params["step_size"])
        sch_params["gamma"] = float(sch_params["gamma"])

        model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score = load_last_model(
            model=model,
            optimizer_class=optimizer.__class__,
            optimizer_params=opt_params,
            scheduler_class=scheduler.__class__,
            scheduler_params=sch_params,
            directory_name=directory_name,
            warm_start_ckpt=cfg["pretrained_ckpt"],
            do_warm_start=cfg["pretrained_ckpt"] is not None,   # null in the config = from scratch
            head_key_substrings=tuple(cfg["reinit_layers"]),
        )
        print(
            f"Starting at epoch {start_epoch} with "
            f"last val loss {last_val_loss:.4f}, "
            f"last val dice {last_val_dice:.4f}, "
            f"best dice {best_dice_score:.4f}"
        )

    # ---- data ----
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name=directory_name,
        full_data_path=cfg["data_csv"],
        test_samples_per_group=int(S["test_samples_per_group"]),
        val_samples_per_group=int(S["val_samples_per_group"]),
        train_samples_total=int(cfg["train_samples"]),
        num_workers=int(S["num_workers"]),
        batch_size=int(S["batch_size"]),
        cache_rate=S["cache_rate"],
    )
    train_csv = os.path.join(directory_name, "train_set.csv")
    test_csv_path = os.path.join(directory_name, "test_set.csv")

    if mode == "train":
        # ---- train ----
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
            best_dice_score=best_dice_score,
            training_strategy=cfg["training_strategy"],
            strategy_schedule=cfg["strategy_schedule"] or [],
        )

    elif mode == "test":
        # ---- test ----
        sample_batch = next(iter(test_loader), None)
        if sample_batch:
            print(f"Sample batch keys: {list(sample_batch.keys())}")
        else:
            print("Test loader is empty or not loading data correctly.")

        test(
            test_loader=test_loader,
            model=model,
            directory_name=directory_name,
            test_csv=test_csv_path,
        )
        print("All done.")
