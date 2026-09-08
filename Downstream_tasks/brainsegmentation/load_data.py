import os
import csv
import random
from collections import defaultdict
import pandas as pd
import csv
import os
import random
import numpy as np
import torch
from collections import defaultdict
from monai.data import CacheDataset, ThreadDataLoader, list_data_collate
from transforms import *
from transforms import train_transforms, val_transforms, test_transforms
from train import *
from load_data import *
import os
import pandas as pd
import numpy as np

from monai.data import CacheDataset, ThreadDataLoader
from monai.transforms import Compose
import os
import pandas as pd
import numpy as np
from monai.data import CacheDataset, ThreadDataLoader
from monai.transforms import Compose
import os, numpy as np, pandas as pd
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
from monai.data import CacheDataset, ThreadDataLoader, list_data_collate as monai_list_data_collate



def load_data(
    directory_name,
    full_data_path,
    test_samples_total=10,
    val_samples_total=10,
    train_samples_total=None,
    train_transforms=train_transforms,
    val_transforms=val_transforms,
    test_transforms=test_transforms,
    cache_rate=1.0,
    num_workers=0,
    batch_size=2,
    seed=42,
):
    #------------------------------------------------
    # Load master CSV
    # --------------------------------------------------

    df = pd.read_csv(full_data_path)

    # Require img and seg columns
    required = {"img", "seg"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns {missing} "
            f"in CSV {full_data_path}"
        )

    # Remove duplicated rows and rows with missing information
    df = (
        df.drop_duplicates()
        .dropna(subset=["img", "seg"])
        .reset_index(drop=True)
    )

    # Clean strings
    for c in ["img", "seg"]:
        df[c] = df[c].astype(str).str.strip()

    print(f"\nTotal cases: {len(df)}")

    # --------------------------------------------------
    # Check that image and segmentation files exist
    # --------------------------------------------------

    def _exists(p: str) -> bool:
        try:
            return isinstance(p, str) and os.path.exists(p)
        except Exception:
            return False

    exist_mask = (
        df["img"].apply(_exists)
        & df["seg"].apply(_exists)
    )

    df = df[exist_mask].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(
            "No valid rows with existing img/seg paths."
        )

    print(f"Total valid cases after checking paths: {len(df)}")

    # --------------------------------------------------
    # Shuffle and split
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    idx = np.arange(len(df))
    rng.shuffle(idx)

    total = len(idx)

    test_count = min(
        int(test_samples_total),
        total,
    )

    val_count = min(
        int(val_samples_total),
        max(0, total - test_count),
    )

    remaining = max(
        0,
        total - test_count - val_count,
    )

    train_count = (
        remaining
        if train_samples_total is None
        else min(
            int(train_samples_total),
            remaining,
        )
    )

    # --------------------------------------------------
    # Create test set
    # --------------------------------------------------

    test_df = df.iloc[
        idx[:test_count]
    ].copy()

    # --------------------------------------------------
    # Create validation set
    # --------------------------------------------------

    val_df = df.iloc[
        idx[
            test_count:
            test_count + val_count
        ]
    ].copy()

    # --------------------------------------------------
    # Create training set
    # --------------------------------------------------

    train_df = df.iloc[
        idx[
            test_count + val_count:
            test_count + val_count + train_count
        ]
    ].copy()

    # Reset dataframe indices
    test_df = test_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)

    # --------------------------------------------------
    # Save CSV files
    # --------------------------------------------------

    os.makedirs(
        directory_name,
        exist_ok=True,
    )

    test_csv = os.path.join(
        directory_name,
        "test_set.csv",
    )

    val_csv = os.path.join(
        directory_name,
        "val_set.csv",
    )

    train_csv = os.path.join(
        directory_name,
        "train_set.csv",
    )

    cols = ["img", "seg"]

    test_df[cols].to_csv(
        test_csv,
        index=False,
    )

    val_df[cols].to_csv(
        val_csv,
        index=False,
    )

    train_df[cols].to_csv(
        train_csv,
        index=False,
    )

    print(
        f"✅ Random split complete — "
        f"Total: {total}, "
        f"Train: {len(train_df)}, "
        f"Val: {len(val_df)}, "
        f"Test: {len(test_df)}"
    )

    # --------------------------------------------------
    # Default transforms — ensure tensors, not lists/paths
    # --------------------------------------------------

    keys = ["img", "seg"]

    def _default_tx():
        return Compose([
            LoadImaged(
                keys=keys,
                ensure_channel_first=True,
            ),
            EnsureTyped(
                keys=["img"],
                dtype=torch.float32,
            ),
            EnsureTyped(
                keys=["seg"],
                dtype=torch.int64,
            ),
        ])

    train_transforms = (
        train_transforms
        or _default_tx()
    )

    val_transforms = (
        val_transforms
        or _default_tx()
    )

    test_transforms = (
        test_transforms
        or _default_tx()
    )

    # --------------------------------------------------
    # Convert dataframe to MONAI dictionary list
    # --------------------------------------------------

    def _to_monai_list(frame: pd.DataFrame):
        return [
            {
                "img": r["img"],
                "seg": r["seg"],
            }
            for _, r in frame.iterrows()
        ]

    # --------------------------------------------------
    # Create datasets
    # --------------------------------------------------

    ds_train = CacheDataset(
        _to_monai_list(train_df),
        train_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_val = CacheDataset(
        _to_monai_list(val_df),
        val_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_test = CacheDataset(
        _to_monai_list(test_df),
        test_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    # --------------------------------------------------
    # Create DataLoaders
    # --------------------------------------------------

    train_loader = ThreadDataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=monai_list_data_collate,
    )

    val_loader = ThreadDataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=monai_list_data_collate,
    )

    test_loader = ThreadDataLoader(
        ds_test,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=monai_list_data_collate,
    )

    print(
        f"📦 CacheDataset sizes — "
        f"Train: {len(ds_train)}, "
        f"Val: {len(ds_val)}, "
        f"Test: {len(ds_test)}"
    )

    return (
        ds_train,
        train_loader,
        ds_val,
        val_loader,
        ds_test,
        test_loader,
    )




def load_last_model(
    model,
    optimizer_class,
    optimizer_params,
    scheduler_class,
    scheduler_params,
    directory_name,
    map_location=None,
    # --- NEW controls ---
    warm_start_ckpt="/home/tasneem4/projects/def-rmsouza/tasneem4/swinunetr_multitask_jointTF/last_model.pth",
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
        last_val_loss = checkpoint.get("val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")
        best_val_loss = checkpoint.get("best_val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")

        print(f"[Resume] Loaded task checkpoint: {task_last_path}", flush=True)
        print(f"[Resume] Next epoch: {start_epoch}", flush=True)

        return model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss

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
        best_val_loss = float("inf")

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

        return model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss

    # -------------------------
    # (3) START FROM SCRATCH
    # -------------------------
    print("[Init] No task checkpoint to resume and warm-start not applied. Starting from scratch.", flush=True)
    optimizer = optimizer_class(model.parameters(), **optimizer_params)
    scheduler = scheduler_class(optimizer, **scheduler_params)
    return model, optimizer, scheduler, 1, float("inf"), float("inf")
