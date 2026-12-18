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
    test_samples_total=20,
    val_samples_total=16,
    train_samples_total=None,
    train_transforms=train_transforms,
    val_transforms=val_transforms,
    test_transforms=test_transforms,
    cache_rate=0.0,
    num_workers=0,
    batch_size=2,
    seed=42,
):
    # ==================================================
    # Load master CSV
    # ==================================================

    df = pd.read_csv(full_data_path)

    required = {"img", "seg"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns {missing} "
            f"in CSV {full_data_path}"
        )

    # Remove duplicate / incomplete rows
    df = (
        df.drop_duplicates()
        .dropna(subset=["img", "seg"])
        .reset_index(drop=True)
    )

    # Clean paths
    for c in ["img", "seg"]:
        df[c] = df[c].astype(str).str.strip()

    print(f"\nTotal cases in CSV: {len(df)}")

    # ==================================================
    # Check that image and segmentation paths exist
    # ==================================================

    def _exists(p):
        try:
            return isinstance(p, str) and os.path.exists(p)
        except Exception:
            return False

    exist_mask = (
        df["img"].apply(_exists)
        & df["seg"].apply(_exists)
    )

    missing_df = df[~exist_mask]

    if len(missing_df) > 0:
        print(
            f"WARNING: removing {len(missing_df)} cases "
            f"because img/seg files do not exist."
        )

    df = df[exist_mask].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError(
            "No valid rows with existing img/seg paths."
        )

    print(
        f"Total valid cases after checking paths: {len(df)}"
    )

    # ==================================================
    # Determine center from filename
    # ==================================================

    def get_center(img_path):
        """
        Determine center/dataset from the filename.

        Examples
        --------
        MMRR_21_1_t1weighted_brain.nii.gz
            -> MMRR

        OASIS_TRT_20_5_t1weighted_brain.nii.gz
            -> OASIS_TRT

        The center is defined as the leading non-numeric
        components before the first numeric component.
        """

        filename = os.path.basename(img_path)

        # Remove known suffix
        filename = filename.replace(
            "_t1weighted_brain.nii.gz",
            ""
        )

        parts = filename.split("_")

        center_parts = []

        for part in parts:

            # Stop once subject/index numbers start
            if part.isdigit():
                break

            center_parts.append(part)

        if len(center_parts) == 0:
            return parts[0]

        return "_".join(center_parts)

    df["center"] = df["img"].apply(get_center)

    # ==================================================
    # Show full center distribution
    # ==================================================

    print("\n========================================")
    print("CENTER DISTRIBUTION — FULL DATASET")
    print("========================================")

    print(
        df["center"]
        .value_counts()
        .sort_index()
    )

    # ==================================================
    # Identify OASIS
    # ==================================================
    #
    # IMPORTANT:
    #
    # OASIS cannot enter validation or test.
    #
    # However, we DO NOT force every OASIS case into
    # the final training set.
    #
    # Instead:
    #   - all OASIS cases remain available to training
    #   - the requested training subset is then sampled
    #     across ALL training centers, including OASIS
    # ==================================================

    oasis_mask = (
        df["center"]
        .astype(str)
        .str.upper()
        .str.startswith("OASIS")
    )

    oasis_df = (
        df[oasis_mask]
        .copy()
        .reset_index(drop=True)
    )

    non_oasis_df = (
        df[~oasis_mask]
        .copy()
        .reset_index(drop=True)
    )

    print("\n========================================")
    print("OASIS RESTRICTION")
    print("========================================")

    print(
        f"OASIS cases available for training only: "
        f"{len(oasis_df)}"
    )

    print(
        f"Non-OASIS cases available initially: "
        f"{len(non_oasis_df)}"
    )

    # ==================================================
    # Ensure enough non-OASIS cases for val + test
    # ==================================================

    required_eval = (
        int(test_samples_total)
        + int(val_samples_total)
    )

    if len(non_oasis_df) < required_eval:
        raise ValueError(
            f"Need at least {required_eval} non-OASIS cases "
            f"for test={test_samples_total} and "
            f"val={val_samples_total}, but only "
            f"{len(non_oasis_df)} are available."
        )

    rng = np.random.default_rng(seed)

    # ==================================================
    # Helper 1:
    # proportional stratification with exact sample count
    #
    # Used for validation and test.
    # ==================================================

    def stratified_sample_exact(
        frame,
        n_samples,
        group_col,
        rng,
    ):
        """
        Select exactly `n_samples` while approximately
        preserving the original distribution of centers.

        Returns
        -------
        selected_df
        remaining_df
        """

        frame = (
            frame.copy()
            .reset_index(drop=True)
        )

        n_samples = int(n_samples)

        if n_samples == 0:
            return (
                frame.iloc[0:0].copy(),
                frame.copy(),
            )

        if n_samples > len(frame):
            raise ValueError(
                f"Requested {n_samples} samples from only "
                f"{len(frame)} available cases."
            )

        counts = (
            frame[group_col]
            .value_counts()
            .sort_index()
        )

        proportions = counts / counts.sum()

        # Ideal number from every center
        raw_allocation = (
            proportions * n_samples
        )

        # Start with floor
        allocation = np.floor(
            raw_allocation
        ).astype(int)

        # Never request more than exists
        allocation = allocation.clip(
            upper=counts
        )

        slots_left = (
            n_samples
            - int(allocation.sum())
        )

        # Largest-remainder allocation
        remainders = (
            raw_allocation
            - np.floor(raw_allocation)
        ).sort_values(
            ascending=False
        )

        while slots_left > 0:

            made_assignment = False

            for center in remainders.index:

                if allocation[center] < counts[center]:

                    allocation[center] += 1
                    slots_left -= 1

                    made_assignment = True

                    if slots_left == 0:
                        break

            # Safety fallback
            if not made_assignment:

                for center in counts.index:

                    if allocation[center] < counts[center]:

                        allocation[center] += 1
                        slots_left -= 1

                        made_assignment = True

                        if slots_left == 0:
                            break

            if not made_assignment:
                raise RuntimeError(
                    "Could not complete stratified allocation."
                )

        # ----------------------------------------------
        # Select actual subjects
        # ----------------------------------------------

        selected_indices = []

        for center, n_center in allocation.items():

            n_center = int(n_center)

            if n_center <= 0:
                continue

            center_indices = frame.index[
                frame[group_col] == center
            ].to_numpy()

            chosen = rng.choice(
                center_indices,
                size=n_center,
                replace=False,
            )

            selected_indices.extend(
                chosen.tolist()
            )

        selected_indices = np.asarray(
            selected_indices,
            dtype=int,
        )

        rng.shuffle(selected_indices)

        selected_df = (
            frame.loc[selected_indices]
            .copy()
            .reset_index(drop=True)
        )

        remaining_df = (
            frame.drop(index=selected_indices)
            .copy()
            .reset_index(drop=True)
        )

        if len(selected_df) != n_samples:
            raise RuntimeError(
                f"Expected {n_samples} selected samples, "
                f"but obtained {len(selected_df)}."
            )

        return selected_df, remaining_df

    # ==================================================
    # Helper 2:
    # BALANCED sampling across centers
    #
    # Used for TRAINING.
    #
    # Unlike proportional sampling, this tries to give
    # each center approximately the same number of cases.
    # ==================================================

    def balanced_sample_exact(
        frame,
        n_samples,
        group_col,
        rng,
    ):
        """
        Select exactly n_samples while distributing them
        as evenly as possible across centers.

        Example:
        --------
        If there are 5 centers and n_samples=10,
        this attempts approximately:

            center1 = 2
            center2 = 2
            center3 = 2
            center4 = 2
            center5 = 2

        subject to the number of cases actually available
        within each center.
        """

        frame = (
            frame.copy()
            .reset_index(drop=True)
        )

        n_samples = int(n_samples)

        if n_samples == 0:
            return (
                frame.iloc[0:0].copy(),
                frame.copy(),
            )

        if n_samples > len(frame):
            raise ValueError(
                f"Requested {n_samples} training samples "
                f"from only {len(frame)} available cases."
            )

        centers = sorted(
            frame[group_col]
            .dropna()
            .unique()
            .tolist()
        )

        if len(centers) == 0:
            raise ValueError(
                "No centers were detected in training pool."
            )

        # ----------------------------------------------
        # Randomize order inside each center
        # ----------------------------------------------

        available = {}

        for center in centers:


            indices = frame.index[
                frame[group_col] == center
            ].to_numpy()

            indices = rng.permutation(indices)

            available[center] = list(indices)


        selected_indices = []

        # ----------------------------------------------
        # Randomize center order once so that if the
        # requested number cannot divide equally across
        # centers, the same alphabetically-first centers
        # are not always favored.
        # ----------------------------------------------

        center_order = centers.copy()
        rng.shuffle(center_order)

        # ----------------------------------------------
        # Round-robin:
        #
        # one from every center,
        # then second from every center,
        # etc.
        # ----------------------------------------------

        while len(selected_indices) < n_samples:

            made_selection = False

            for center in center_order:

                if len(selected_indices) >= n_samples:
                    break

                if len(available[center]) > 0:

                    selected_indices.append(
                        available[center].pop()
                    )

                    made_selection = True

            if not made_selection:
                break

        if len(selected_indices) != n_samples:
            raise RuntimeError(
                f"Could only select "
                f"{len(selected_indices)} of "
                f"{n_samples} requested training cases."
            )

        selected_df = (
            frame.loc[selected_indices]
            .copy()
            .reset_index(drop=True)
        )

        remaining_df = (
            frame.drop(index=selected_indices)
            .copy()
            .reset_index(drop=True)
        )

        return selected_df, remaining_df

    # ==================================================
    # TEST SET
    #
    # OASIS is NOT eligible.
    # ==================================================

    test_df, remaining_non_oasis = (
        stratified_sample_exact(
            frame=non_oasis_df,
            n_samples=int(test_samples_total),
            group_col="center",
            rng=rng,
        )
    )

    # ==================================================
    # VALIDATION SET
    #
    # OASIS is NOT eligible.
    # Sampling occurs after test subjects were removed.
    # ==================================================

    val_df, remaining_non_oasis = (
        stratified_sample_exact(
            frame=remaining_non_oasis,
            n_samples=int(val_samples_total),
            group_col="center",
            rng=rng,
        )
    )

    # ==================================================
    # TRAINING CANDIDATE POOL
    #
    # Remaining non-OASIS
    # +
    # ALL OASIS
    #
    # OASIS is AVAILABLE here, but is not automatically
    # forced into the final selected training subset.
    # ==================================================

    train_pool = pd.concat(
        [
            remaining_non_oasis,
            oasis_df,
        ],
        ignore_index=True,
    )

    print("\n========================================")
    print("TRAINING CANDIDATE POOL")
    print("========================================")

    print(
        f"Total training candidates: "
        f"{len(train_pool)}"
    )

    print("\nTraining candidate centers:")

    print(
        train_pool["center"]
        .value_counts()
        .sort_index()
    )

    # ==================================================
    # Create final training set
    # ==================================================

    if train_samples_total is None:

        # Use the entire remaining training pool
        train_df = train_pool.copy()

        # Shuffle
        train_df = (
            train_df.sample(
                frac=1.0,
                random_state=seed,
            )
            .reset_index(drop=True)
        )

    else:

        requested_train = int(
            train_samples_total
        )

        if requested_train <= 0:
            raise ValueError(
                "train_samples_total must be > 0."
            )

        if requested_train > len(train_pool):
            raise ValueError(
                f"Requested train_samples_total="
                f"{requested_train}, but only "
                f"{len(train_pool)} training candidates "
                f"remain after creating validation and "
                f"test sets."
            )

        # ----------------------------------------------
        # Balanced across ALL training centers,
        # including OASIS
        # ----------------------------------------------

        train_df, _ = balanced_sample_exact(
            frame=train_pool,
            n_samples=requested_train,
            group_col="center",
            rng=rng,
        )

        # Final shuffle
        train_df = (
            train_df.sample(
                frac=1.0,
                random_state=seed,
            )
            .reset_index(drop=True)
        )

    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # ==================================================
    # Safety checks
    # ==================================================

    if len(test_df) != int(test_samples_total):
        raise RuntimeError(
            f"Test set has {len(test_df)} subjects "
            f"instead of {test_samples_total}."
        )

    if len(val_df) != int(val_samples_total):
        raise RuntimeError(
            f"Validation set has {len(val_df)} subjects "
            f"instead of {val_samples_total}."
        )

    if train_samples_total is not None:

        if len(train_df) != int(train_samples_total):
            raise RuntimeError(
                f"Training set has {len(train_df)} subjects "
                f"instead of {train_samples_total}."
            )

    # --------------------------------------------------
    # Absolutely NO OASIS in test or validation
    # --------------------------------------------------

    oasis_in_test = (
        test_df["center"]
        .astype(str)
        .str.upper()
        .str.startswith("OASIS")
        .sum()
    )

    oasis_in_val = (
        val_df["center"]
        .astype(str)
        .str.upper()
        .str.startswith("OASIS")
        .sum()
    )

    if oasis_in_test != 0:
        raise RuntimeError(
            f"ERROR: {oasis_in_test} OASIS cases "
            f"found in test set."
        )

    if oasis_in_val != 0:
        raise RuntimeError(
            f"ERROR: {oasis_in_val} OASIS cases "
            f"found in validation set."
        )

    # --------------------------------------------------
    # Ensure no subject overlap
    # --------------------------------------------------

    train_imgs = set(train_df["img"])
    val_imgs = set(val_df["img"])
    test_imgs = set(test_df["img"])

    if not train_imgs.isdisjoint(val_imgs):
        raise RuntimeError(
            "Train and validation sets overlap."
        )

    if not train_imgs.isdisjoint(test_imgs):
        raise RuntimeError(
            "Train and test sets overlap."
        )

    if not val_imgs.isdisjoint(test_imgs):
        raise RuntimeError(
            "Validation and test sets overlap."
        )

    # ==================================================
    # Print final split distributions
    # ==================================================

    print("\n========================================")
    print("FINAL SPLIT")
    print("========================================")

    print(f"Train: {len(train_df)}")
    print(f"Val:   {len(val_df)}")
    print(f"Test:  {len(test_df)}")

    print("\n---------- TRAIN CENTERS ----------")

    print(
        train_df["center"]
        .value_counts()
        .sort_index()
    )

    print("\n---------- VAL CENTERS ------------")

    print(
        val_df["center"]
        .value_counts()
        .sort_index()
    )

    print("\n---------- TEST CENTERS -----------")

    print(
        test_df["center"]
        .value_counts()
        .sort_index()
    )

    # ==================================================
    # OASIS check
    # ==================================================

    oasis_in_train = (
        train_df["center"]
        .astype(str)
        .str.upper()
        .str.startswith("OASIS")
        .sum()
    )

    print("\n---------- OASIS CHECK ------------")

    print(
        f"OASIS in training:   {oasis_in_train}"
    )

    print(
        f"OASIS in validation: {oasis_in_val}"
    )

    print(
        f"OASIS in test:       {oasis_in_test}"
    )

    # ==================================================
    # Warn if training size is too small to represent
    # every available center
    # ==================================================

    available_train_centers = (
        train_pool["center"]
        .nunique()
    )

    represented_train_centers = (
        train_df["center"]
        .nunique()
    )

    print("\n---------- TRAIN CENTER COVERAGE ----------")

    print(
        f"Centers available in training pool: "
        f"{available_train_centers}"
    )

    print(
        f"Centers represented in selected training set: "
        f"{represented_train_centers}"
    )

    if (
        train_samples_total is not None
        and int(train_samples_total)
        < available_train_centers
    ):
        print(
            "WARNING: train_samples_total is smaller "
            "than the number of available centers, "
            "so it is mathematically impossible to "
            "include every center in this training subset."
        )

    # ==================================================
    # Save split CSV files
    # ==================================================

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

    # Save center for auditing only
    save_cols = [
        "img",
        "seg",
        "center",
    ]

    test_df[save_cols].to_csv(
        test_csv,
        index=False,
    )

    val_df[save_cols].to_csv(
        val_csv,
        index=False,
    )

    train_df[save_cols].to_csv(
        train_csv,
        index=False,
    )

    print("\n========================================")
    print("SAVED SPLITS")
    print("========================================")

    print(train_csv)
    print(val_csv)
    print(test_csv)

    # ==================================================
    # Default transforms
    # ==================================================

    keys = [
        "img",
        "seg",
    ]

    def _default_tx():

        return Compose(
            [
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
            ]
        )

    train_transforms_final = (
        train_transforms
        if train_transforms is not None
        else _default_tx()
    )

    val_transforms_final = (
        val_transforms
        if val_transforms is not None
        else _default_tx()
    )

    test_transforms_final = (
        test_transforms
        if test_transforms is not None
        else _default_tx()
    )

    # ==================================================
    # Convert DataFrames to MONAI dictionary lists
    #
    # IMPORTANT:
    # Do NOT include "center" here.
    #
    # It is a string and is needed only for auditing
    # the split, not for model training.
    # ==================================================

    def _to_monai_list(frame):

        return [
            {
                "img": row["img"],
                "seg": row["seg"],
            }
            for _, row in frame.iterrows()
        ]

    # ==================================================
    # Create datasets
    # ==================================================

    ds_train = CacheDataset(
        data=_to_monai_list(train_df),
        transform=train_transforms_final,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_val = CacheDataset(
        data=_to_monai_list(val_df),
        transform=val_transforms_final,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_test = CacheDataset(
        data=_to_monai_list(test_df),
        transform=test_transforms_final,
        cache_rate=1.0,  # Always cache test set
        num_workers=num_workers,
    )

    # ==================================================
    # Create DataLoaders
    # ==================================================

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
        f"\n📦 CacheDataset sizes — "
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
