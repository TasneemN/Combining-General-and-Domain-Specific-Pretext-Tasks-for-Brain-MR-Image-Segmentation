import pandas as pd
import os
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader

from transforms import *
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader
from monai.data import Dataset, DataLoader, pad_list_data_collate
from transforms import (
    train_transforms_multitask,
    val_transforms_multitask,
    test_transforms_multitask,
)

def load_multitask_dataloaders(
    full_csv="/work/souza_lab/tasneem/perfectdataset/matched_files.csv",
    output_dir="swinunetr_multitask_joint",  # this should match directory_name in main()
    batch_size_train=2,
    batch_size_val=2,
    batch_size_test=1,
    num_workers=0,
):
    """
    Build train/val/test splits once, then return DataLoaders for both tasks:
      (A) voxel-level age prediction
      (B) inpainting / reconstruction

    Assumptions in matched_files.csv:
      - imgs: path to the T1w volume (string, .nii.gz)
      - age: path to voxel-level age map           (label used for training the age head)
      - nonnoisyage: path to denoised age map      (label used for val/test)
      - mask: path to mask image
      - chronological_age: scalar (used only for stratification)
      - Sex: "M" / "F"
      - ID: subject ID
    """

    # -------------------------------------------------
    # 1. Load the metadata table
    # -------------------------------------------------
    full_data = pd.read_csv(full_csv)
    print("Columns:", full_data.columns.tolist())
    print(full_data.head())

    # Add helper columns
    full_data["Prefix"] = full_data["ID"]
    full_data["SexGroup"] = full_data["Sex"].map({"M": "Male", "F": "Female"})

    # age binning for stratified split
    bins = [18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    labels = [
        "18-20", "20-25", "25-30", "30-35", "35-40", "40-45",
        "45-50", "50-55", "55-60", "60-65", "65-70", "70-75", "75-80"
    ]
    full_data["AgeGroup"] = pd.cut(
        full_data["chronological_age"],
        bins=bins,
        labels=labels,
        right=False,
    )
    full_data["StratifyGroup"] = (
        full_data["Sex"] + "_" + full_data["AgeGroup"].astype(str)
    )

    # remove rows we cannot stratify
    full_data = full_data[~full_data["StratifyGroup"].isnull()].reset_index(drop=True)

    # -------------------------------------------------
    # 2. Make train/val/test split (stratified)
    # -------------------------------------------------
    try:
        train_val_data, test_data = train_test_split(
            full_data,
            test_size=0.15,  # 15% test
            stratify=full_data["StratifyGroup"],
            random_state=42,
        )

        train_data, val_data = train_test_split(
            train_val_data,
            test_size=0.2941,  # ~25% of total -> validation
            stratify=train_val_data["StratifyGroup"],
            random_state=42,
        )
    except Exception as e:
        print("Split error:", e)
        print(full_data["StratifyGroup"].value_counts())
        raise

    # -------------------------------------------------
    # 3. Save the splits for reproducibility
    # -------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)

    train_csv_path = os.path.join(output_dir, "train_set.csv")
    val_csv_path   = os.path.join(output_dir, "val_set.csv")
    test_csv_path  = os.path.join(output_dir, "test_set.csv")

    train_data.to_csv(train_csv_path, index=False)
    val_data.to_csv(val_csv_path, index=False)
    test_data.to_csv(test_csv_path, index=False)

    # -------------------------------------------------
    # 4. Build record dicts for each task
    # -------------------------------------------------

    # ---- Age head task ----
    # Training uses the "age" label (possibly noisy)
    # Validation/testing uses "nonnoisyage" label (cleaner)
    # -------------------------------------------------
    # 4. Build one multitask record list
    # -------------------------------------------------

    def make_multitask_records(df, split):
        records = []

        for _, row in df.iterrows():
            if split == "train":
                records.append({
                    "img": row["imgs"],
                    "age": row["age"],
                    "mask": row["mask"],
                })
            else:
                records.append({
                    "img": row["imgs"],
                    "nonnoisyage": row["nonnoisyage"],
                    "mask": row["mask"],
                })

        return records

    train_list = make_multitask_records(train_data, split="train")
    val_list   = make_multitask_records(val_data, split="val")
    test_list  = make_multitask_records(test_data, split="test")

    # -------------------------------------------------
    # 5. Wrap with CacheDataset + ThreadDataLoader
    # -------------------------------------------------

    ds_train = CacheDataset(
        data=train_list,
        transform=train_transforms_multitask,
        cache_rate=1.0,
        num_workers=num_workers,
    )

    ds_val = CacheDataset(
        data=val_list,
        transform=val_transforms_multitask,
        cache_rate=1.0,
        num_workers=num_workers,
    )

    ds_test = CacheDataset(
        data=test_list,
        transform=test_transforms_multitask,
        cache_rate=1.0,
        num_workers=num_workers,
    )

    train_loader = ThreadDataLoader(
        ds_train,
        num_workers=num_workers,
        batch_size=batch_size_train,
        shuffle=True,
        drop_last=True,
    )

    val_loader = ThreadDataLoader(
        ds_val,
        num_workers=num_workers,
        batch_size=batch_size_val,
        shuffle=False,
        drop_last=False,
    )

    test_loader = ThreadDataLoader(
        ds_test,
        num_workers=num_workers,
        batch_size=batch_size_test,
        shuffle=False,
        drop_last=False,
    )

    # -------------------------------------------------
    # 6. Return
    # -------------------------------------------------

    return {
        "ds_train": ds_train,
        "train_loader": train_loader,
        "ds_val": ds_val,
        "val_loader": val_loader,
        "ds_test": ds_test,
        "test_loader": test_loader,
        "splits": {
            "train_csv": train_csv_path,
            "val_csv": val_csv_path,
            "test_csv": test_csv_path,
            "output_dir": output_dir,
        },
    }