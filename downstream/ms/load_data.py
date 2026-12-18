import os
import re
import argparse
import random
import numpy as np
import torch
import wandb
import pandas as pd
import nibabel as nib
import yaml

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from collections import defaultdict
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
from monai.metrics import DiceMetric, SSIMMetric, HausdorffDistanceMetric
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction
from monai.data import CacheDataset, ThreadDataLoader,list_data_collate, list_data_collate as monai_list_data_collate
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, RandSpatialCropd,RandCropByLabelClassesd,
    EnsureTyped, ConcatItemsd, DeleteItemsd, CastToTyped
)
from monai.inferers import sliding_window_inference
from monai.inferers import SlidingWindowInferer
from monai.metrics import DiceMetric, SSIMMetric
from monai.losses import DiceCELoss
from monai.losses import DiceLoss
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction
from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from transforms import *

# -----------------------------
#########loading data#########
# -----------------------------
def load_data(
    directory_name,
    full_data_path,
    test_samples_per_group=15,
    val_samples_per_group=20,
    train_samples_total=None,
    train_transforms=train_transforms,
    val_transforms=val_transforms,
    test_transforms=test_transforms,
    cache_rate=1.0,
    num_workers=0,
    batch_size=2,
    seed=42,
):
    import os, numpy as np, pandas as pd, torch

    from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
    from monai.data import CacheDataset, ThreadDataLoader, list_data_collate as monai_list_data_collate

    df = pd.read_csv(full_data_path)

    # require all three columns (you checked existence of all 3 files already)
    required = {"img", "seg", "t2f"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {missing} in CSV {full_data_path}")

    df = df.drop_duplicates().dropna(subset=["img", "seg", "t2f"]).reset_index(drop=True)
    for c in ["img", "seg", "t2f"]:
        df[c] = df[c].astype(str).str.strip()
    # Patient grouping: P10_T1_T1.nii.gz, P10_T2_T1.nii.gz, P10_T3_T1.nii.gz -> patient_id = "P10"
    df["patient_id"] = df["img"].apply(lambda p: os.path.basename(p).split("_")[0])



    def _exists(p: str) -> bool:
        try: return isinstance(p, str) and os.path.exists(p)
        except Exception: return False

    exist_mask = df["img"].apply(_exists) & df["seg"].apply(_exists) & df["t2f"].apply(_exists)

    df = df[exist_mask].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No valid rows with existing img/seg/t2f paths.")


    # shuffle & split
    # shuffle & split (PATIENT-WISE; prevents leakage across timepoints)
   # shuffle & split (PATIENT-GROUPED, targets are in IMAGES/ROWS)
    rng = np.random.default_rng(seed)

    # stable patient list then shuffle for reproducibility
    patients = np.array(sorted(df["patient_id"].unique()))
    rng.shuffle(patients)

    # count how many images (rows) each patient has
    counts = df["patient_id"].value_counts().to_dict()

    test_target = int(test_samples_per_group)  # now means images, not patients
    val_target  = int(val_samples_per_group)

    test_ids, val_ids, train_ids = [], [], []
    test_imgs = val_imgs = 0

    i = 0
    # 1) fill TEST until >= test_target images
    while i < len(patients) and test_imgs < test_target:
        pid = patients[i]
        test_ids.append(pid)
        test_imgs += counts.get(pid, 0)
        i += 1

    # 2) fill VAL until >= val_target images (continuing from where test ended)
    while i < len(patients) and val_imgs < val_target:
        pid = patients[i]
        val_ids.append(pid)
        val_imgs += counts.get(pid, 0)
        i += 1

    # 3) remaining patients are TRAIN
    train_ids = list(patients[i:])

    # Optional: limit TRAINING size by images (still patient-grouped)
    if train_samples_total is not None:
        train_target = int(train_samples_total)
        kept, kept_imgs = [], 0
        for pid in train_ids:
            if kept_imgs >= train_target:
                break
            kept.append(pid)
            kept_imgs += counts.get(pid, 0)
        train_ids = kept

    # build split dfs
    test_df  = df[df["patient_id"].isin(test_ids)].copy()
    val_df   = df[df["patient_id"].isin(val_ids)].copy()
    train_df = df[df["patient_id"].isin(train_ids)].copy()

    total = len(df)

    assert set(test_df["patient_id"]).isdisjoint(val_df["patient_id"])
    assert set(test_df["patient_id"]).isdisjoint(train_df["patient_id"])
    assert set(val_df["patient_id"]).isdisjoint(train_df["patient_id"])



    os.makedirs(directory_name, exist_ok=True)
    test_csv  = os.path.join(directory_name, "test_set.csv")
    val_csv   = os.path.join(directory_name, "val_set.csv")
    train_csv = os.path.join(directory_name, "train_set.csv")
    cols = ["img","seg","t2f"]
    test_df[cols].to_csv(test_csv, index=False)
    val_df[cols].to_csv(val_csv, index=False)
    train_df[cols].to_csv(train_csv, index=False)

    print(
        f"✅ Patient-grouped split complete — Total rows: {total} | "
        f"Test: {len(test_df)} (target≥{test_target}), "
        f"Val: {len(val_df)} (target≥{val_target}), "
        f"Train: {len(train_df)}"
    )


    # default transforms — ensure tensors, not lists/paths
    keys = ["img","t2f","seg"]
    def _default_tx():
        return Compose([
            LoadImaged(keys=keys, ensure_channel_first=True),
            EnsureTyped(keys=["img", "t2f"], dtype=torch.float32),
            EnsureTyped(keys=["seg"], dtype=torch.int64),
        ])

    train_transforms = train_transforms or _default_tx()
    val_transforms   = val_transforms   or _default_tx()
    test_transforms  = test_transforms  or _default_tx()

    def _to_monai_list(frame: pd.DataFrame):
        return [{"img": r["img"], "t2f": r["t2f"], "seg": r["seg"]} for _, r in frame.iterrows()]


    ds_train = CacheDataset(_to_monai_list(train_df), train_transforms, cache_rate=cache_rate, num_workers=num_workers)
    ds_val   = CacheDataset(_to_monai_list(val_df),   val_transforms,   cache_rate=cache_rate, num_workers=num_workers)
    ds_test  = CacheDataset(_to_monai_list(test_df),  test_transforms,  cache_rate=cache_rate, num_workers=num_workers)

    # IMPORTANT: use MONAI's list_data_collate
    train_loader = ThreadDataLoader(ds_train, batch_size=batch_size, shuffle=True,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)
    val_loader   = ThreadDataLoader(ds_val,   batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)
    test_loader  = ThreadDataLoader(ds_test,  batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)

    print(f"📦 CacheDataset sizes — Train: {len(ds_train)}, Val: {len(ds_val)}, Test: {len(ds_test)}")
    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader

# load_last_model utility

def load_last_model(
    model,
    optimizer_class,
    optimizer_params,
    scheduler_class,
    scheduler_params,
    directory_name,
    map_location=None,
    # --- NEW controls ---
    warm_start_ckpt="/path/to/pretext_run/last_model.pth",
    do_warm_start=True,
    warm_start_flag_name=".warmstart_done",
    head_key_substrings=("out", "output", "final", "logits", "head", "classifier", "seg"),
    resume_if_task_last_exists=True,
):
    """
    Behavior:
      1) If task checkpoint exists in directory_name/last_model.pth and resume_if_task_last_exists=True:
         -> RESUME (load model + optimizer + scheduler + epoch+1).
      2) Else if do_warm_start=True and warm_start_ckpt exists and warm-start flag not present:
         -> WARM-START ONCE (load weights excluding head, reset optimizer/scheduler, start_epoch=1, create flag).
      3) Else:
         -> Start from scratch (new optimizer/scheduler).
    """

    if map_location is None:
        map_location = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_last_path = os.path.join(directory_name, "last_model.pth")
    warm_flag_path = os.path.join(directory_name, warm_start_flag_name)

    # -------------------------
    # (1) RESUME (same task)
    # -------------------------
    if resume_if_task_last_exists and os.path.exists(task_last_path):

        checkpoint = torch.load(task_last_path, map_location=map_location)

        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        # strip "module." if present
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=False)

        optimizer = optimizer_class(model.parameters(), **optimizer_params)
        scheduler = scheduler_class(optimizer, **scheduler_params)

        # load optimizer/scheduler state if present
        if isinstance(checkpoint, dict):
            if "optimizer" in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                except Exception as e:
                    print(f"[Resume] optimizer state not loaded: {e}", flush=True)

            if "scheduler" in checkpoint:
                try:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                except Exception as e:
                    print(f"[Resume] scheduler state not loaded: {e}", flush=True)

        start_epoch = int(checkpoint.get("epoch", 0)) + 1 if isinstance(checkpoint, dict) else 1
        epochs_list = checkpoint.get('epochs_list', list(range(1, start_epoch)))         
#        last_val_loss = checkpoint.get("val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")
#        best_val_loss = checkpoint.get("best_val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")
        last_val_loss = checkpoint.get("val_loss", float("inf"))
        last_val_dice = checkpoint.get("val_dice", -1.0)
        best_dice_score = checkpoint.get("best_dice_score", -1.0)

        print(f"[Resume] Loaded task checkpoint: {task_last_path}", flush=True)
        print(f"[Resume] Next epoch: {start_epoch}", flush=True)

#        return model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss
        return model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score

    # -------------------------
    # (2) WARM-START ONCE (new task)
    # -------------------------
    if do_warm_start and (not os.path.exists(warm_flag_path)) and os.path.exists(warm_start_ckpt):
        checkpoint = torch.load(warm_start_ckpt, map_location="cpu", weights_only=False)

        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        # strip "module." if present
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        # FILTER OUT HEAD KEYS
        filtered = {}
        skipped = []
        for k, v in state_dict.items():
            lk = k.lower()
            if any(s in lk for s in head_key_substrings):
                skipped.append(k)
                continue
            filtered[k] = v

        missing, unexpected = model.load_state_dict(filtered, strict=False)

        # reset optimizer/scheduler for the new task
        optimizer = optimizer_class(model.parameters(), **optimizer_params)
        scheduler = scheduler_class(optimizer, **scheduler_params)

        # warm-start means: start at epoch 1
        start_epoch = 1
        last_val_loss = float("inf")
        last_val_dice = float("-1.0")
        best_dice_score = float("-1.0")

        # create flag so warm-start doesn't happen again for this directory/task
        os.makedirs(directory_name, exist_ok=True)
        with open(warm_flag_path, "w") as f:
            f.write("warmstart_done\n")

        print(f"[WarmStart] Loaded pretrained weights from: {warm_start_ckpt}", flush=True)
        print(f"[WarmStart] Skipped head params: {len(skipped)}", flush=True)
        if skipped:
            print(f"[WarmStart] Example skipped keys: {skipped[:8]}", flush=True)
        if missing:
            print(f"[WarmStart] Missing keys (expected): {missing[:10]} ...", flush=True)
        if unexpected:
            print(f"[WarmStart] Unexpected keys: {unexpected[:10]} ...", flush=True)

        return model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score

    # -------------------------
    # (3) START FROM SCRATCH
    # -------------------------
    print("[Init] No task checkpoint to resume and warm-start not applied. Starting from scratch.", flush=True)
    optimizer = optimizer_class(model.parameters(), **optimizer_params)
    scheduler = scheduler_class(optimizer, **scheduler_params)
    return model, optimizer, scheduler, 1, float("inf"), float("-1.0"), float("-1.0")

