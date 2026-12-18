"""
Cortical parcellation (Mindboggle-101, DKT, 63 classes), T1w.
Pretrained or from scratch (`pretrained_ckpt: null` in config.yaml).

config.yaml in this folder gives what changes between runs: run name, data
CSV, training-set size, pretrained checkpoint, which layers are trained and
which are reinitialized. Every other value is fixed below.

run(cfg, "train") = build the model, warm start or resume, then train().
run(cfg, "test")  = rebuild the model and the same split, then test(), which
                    loads <run folder>/best_model.pth by itself.
"""
import os
import torch
import wandb

from transforms import *
from transforms import train_transforms, val_transforms, test_transforms
from testfunction import *
from load_data import *
from train import *

from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(cfg, mode):
    # ---- W&B ----
    if cfg.get("wandb", True) and wandb.run is None:
        wandb.init(project=cfg["run_name"], settings=wandb.Settings(start_method="offline"))
        wandb.run.name = "x"

    # ---- Run / output dirs ----
    directory_name = cfg["run_name"]
    os.makedirs(directory_name, exist_ok=True)
    directory_name = os.path.abspath(directory_name)
    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")
    training_results_dir = os.path.join(directory_name, "training")
    os.makedirs(training_results_dir, exist_ok=True)
    print(f"[checkpoints] Will save here:\n  best: {checkpoint_path}\n  last: {last_model_path}")

    # ---- Model ----
    NUM_CLASSES = 63
    model = SwinUNETR(
        in_channels=1,
        out_channels=NUM_CLASSES,
        use_checkpoint=True,
    ).to(device)

    # Optional multi-GPU
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    if mode == "train":
        # ---- Optimizer / Scheduler ----
        optimizer_params = {'lr': 1e-3, 'weight_decay': 1e-4}
        optimizer_class = torch.optim.Adam
        scheduler_class = torch.optim.lr_scheduler.StepLR
        scheduler_params = {'step_size': 150, 'gamma': 0.6}
        max_epochs = 300

        model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(
            model=model,
            optimizer_class=optimizer_class,
            optimizer_params=optimizer_params,
            scheduler_class=scheduler_class,
            scheduler_params=scheduler_params,
            directory_name=directory_name,
            warm_start_ckpt=cfg["pretrained_ckpt"],
            do_warm_start=cfg["pretrained_ckpt"] is not None,   # null in the config = from scratch
            head_key_substrings=tuple(cfg["reinit_layers"]),   # layers not loaded from the checkpoint
        )
        print(f"Starting at epoch {start_epoch} with last val loss {last_val_loss:.4f} and best val loss {best_val_loss:.4f}")

        # ---- which layers are trained (config: training_strategy) ----
        # all = whole network (as in the paper; every layer is already trainable)
        # decoder_head = freeze the encoder, train decoder + output head
        # head = freeze everything except the output head
        strategy = cfg["training_strategy"]
        if strategy == "decoder_head":
            freeze_encoder_train_decoder_only(model)
        elif strategy == "head":
            freeze_all_train_head_only(model)
        elif strategy != "all":
            raise ValueError(f"Unknown training_strategy '{strategy}'. Use 'all', 'decoder_head' or 'head'.")


    # ---- Data ----
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name=directory_name,              # write train/val/test_set.csv here
        full_data_path=cfg["data_csv"],
        test_samples_total=20,
        val_samples_total=15,
        train_samples_total=int(cfg["train_samples"]),
        num_workers=0,
        batch_size=8,
    )
    train_csv     = os.path.join(directory_name, "train_set.csv")
    test_csv_path = os.path.join(directory_name, "test_set.csv")

    if mode == "train":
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
        print("Checking a sample batch from test_loader")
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
