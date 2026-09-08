
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader

from transforms import *
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader

from transforms import train_transforms, val_transforms, test_transforms
# train/val/test_transforms are expected to use keys ["t1", "flair", "mask"]


def load_data(
    output_dir: str,
    csv_path: str,
):
    """
    Load and split the dataset into training (70%), validation (20%), and test (10%)
    with:
      - stratification by Sex + AgeGroup
      - grouping so that NORM145A and NORM145B (same base ID) are always in
        the same split.

    CSV must contain columns:
        imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex

    For the inpainting task:
      - imgs  -> T1 path
      - flair -> FLAIR path
      - mask  -> binary brain mask (not the inpainting hole mask)
      - masked inputs are generated on the fly in the transforms.
    """
    # ---------- Load CSV ----------
    full_data = pd.read_csv(csv_path)
    print("Columns in CSV:", full_data.columns.tolist())
    print(full_data.head())

    # Basic columns expected:
    # imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex

    # Internal helper columns
    full_data["Prefix"] = full_data["SubjectID"]
    full_data["chronological_age"] = full_data["Age"]
    full_data["SexGroup"] = full_data["Sex"].map({"M": "Male", "F": "Female"})

    # ---------- Age bins: 20–80 in 5-year intervals ----------
    bins = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    labels = [
        "20-25", "25-30", "30-35", "35-40", "40-45",
        "45-50", "50-55", "55-60", "60-65", "65-70",
        "70-75", "75-80"
    ]

    full_data["AgeGroup"] = pd.cut(
        full_data["chronological_age"],
        bins=bins,
        labels=labels,
        right=False,
    )

    # Filter out subjects outside [20,80)
    before = len(full_data)
    full_data = full_data[~full_data["AgeGroup"].isnull()].copy()
    after = len(full_data)
    print(f"Filtered out {before - after} subjects outside 20–80 years.")
    print("Rows in full_data after filtering:", len(full_data))

    # Stratify group: Sex + AgeGroup
    full_data["StratifyGroup"] = full_data["Sex"] + "_" + full_data["AgeGroup"].astype(str)

    # ---------- Define GroupID so A/B stay together ----------
    # Example: NORM101A, NORM101B -> GroupID = "NORM101"
    full_data["GroupID"] = full_data["SubjectID"].str[:-1]


    # ---------- Group-level DF for splitting ----------
    group_df = (
        full_data
        .groupby("GroupID")["StratifyGroup"]
        .agg(lambda x: x.mode().iat[0] if not x.mode().empty else x.iloc[0])
        .reset_index()
    )

    # ---------- Group-level Train / Val / Test split (70 / 20 / 10) ----------
    try:
        # 10% of groups -> test
        group_train_val, group_test = train_test_split(
            group_df,
            test_size=0.10,
            stratify=group_df["StratifyGroup"],
            random_state=42,
        )

        # Remaining 90% of groups -> train (70%) + val (20% total)
        val_fraction_of_remaining = 0.20 / 0.90  # ~0.2222
        group_train, group_val = train_test_split(
            group_train_val,
            test_size=val_fraction_of_remaining,
            stratify=group_train_val["StratifyGroup"],
            random_state=42,
        )

        # Map group splits back to full_data
        train_data = full_data[full_data["GroupID"].isin(group_train["GroupID"])].copy()
        val_data   = full_data[full_data["GroupID"].isin(group_val["GroupID"])].copy()
        test_data  = full_data[full_data["GroupID"].isin(group_test["GroupID"])].copy()

    except Exception as e:
        print(f"Error during group-wise train_test_split: {e}")
        print("StratifyGroup counts (group level):")
        print(group_df["StratifyGroup"].value_counts())
        raise

    print(f"Train rows: {len(train_data)}, Val rows: {len(val_data)}, Test rows: {len(test_data)}")
    print("Sum of splits:", len(train_data) + len(val_data) + len(test_data))
    print("Rows in full_data after filtering:", len(full_data))

    # Optional overlap checks
    train_ids = set(train_data["GroupID"])
    val_ids   = set(val_data["GroupID"])
    test_ids  = set(test_data["GroupID"])
    print("GroupIDs overlap train/val:", train_ids & val_ids)
    print("GroupIDs overlap train/test:", train_ids & test_ids)
    print("GroupIDs overlap val/test:", val_ids & test_ids)

    # ---------------------------
    # SAVE TRAIN / VAL / TEST CSVs
    # ---------------------------
    os.makedirs(output_dir, exist_ok=True)
    train_csv_path = os.path.join(output_dir, "train_set.csv")
    val_csv_path   = os.path.join(output_dir, "val_set.csv")
    test_csv_path  = os.path.join(output_dir, "test_set.csv")

    # # ---------- Load CSV ----------
    # full_data = pd.read_csv(csv_path)
    # print("Columns in CSV:", full_data.columns.tolist())
    # print("First rows of raw data:")
    # print(full_data.head())

    # # Basic renames for convenience
    # full_data["Prefix"] = full_data["SubjectID"]
    # full_data["chronological_age"] = full_data["Age"]

    # # Optional: human-readable sex group for plots
    # full_data["SexGroup"] = full_data["Sex"].map({"M": "Male", "F": "Female"})

    # # ---------- Age bins & stratification ----------
    # # Adjust bins if you want a different age range
    # bins = [18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    # labels = [
    #     "18-20", "20-25", "25-30", "30-35", "35-40",
    #     "40-45", "45-50", "50-55", "55-60", "60-65",
    #     "65-70", "70-75", "75-80",
    # ]

    # full_data["AgeGroup"] = pd.cut(
    #     full_data["chronological_age"],
    #     bins=bins,
    #     labels=labels,
    #     right=False,
    # )

    # # Drop rows outside the age range
    # before = len(full_data)
    # full_data = full_data[~full_data["AgeGroup"].isnull()].copy()
    # after = len(full_data)
    # print(f"Filtered out {before - after} subjects outside [{bins[0]}, {bins[-1]}) years.")

    # # Stratify by Sex + AgeGroup
    # full_data["StratifyGroup"] = full_data["Sex"] + "_" + full_data["AgeGroup"].astype(str)
    # print("Unique StratifyGroup values:")
    # print(full_data["StratifyGroup"].unique())

    # # ---------- GroupID so A/B stay together ----------
    # # e.g. NORM145A, NORM145B -> GroupID = "NORM145"
    # #full_data["GroupID"] = full_data["SubjectID"].str.extract(r"^(.*\d)")[0]
    # full_data["GroupID"] = full_data["SubjectID"].str[:-1]
    # # Plot overall distribution
    # os.makedirs(output_dir, exist_ok=True)


    # # ------------- Group-level splits (70 / 20 / 10) -------------
    # #group_df = full_data[["GroupID", "StratifyGroup"]].drop_duplicates()
    # # One row per GroupID, pick a representative StratifyGroup (mode)
    # group_df = (
    #     full_data
    #     .groupby("GroupID")["StratifyGroup"]
    #     .agg(lambda x: x.mode().iat[0] if not x.mode().empty else x.iloc[0])
    #     .reset_index()
    # )


    # # 10% of *groups* -> test
    # group_train_val, group_test = train_test_split(
    #     group_df,
    #     test_size=0.10,
    #     stratify=group_df["StratifyGroup"],
    #     random_state=42,
    # )

    # # Remaining 90% of groups -> train + val
    # val_fraction_of_remaining = 0.20 / 0.90  # => overall 20%
    # group_train, group_val = train_test_split(
    #     group_train_val,
    #     test_size=val_fraction_of_remaining,
    #     stratify=group_train_val["StratifyGroup"],
    #     random_state=42,
    # )

    # # Map group splits back to the full rows
    # train_data = full_data[full_data["GroupID"].isin(group_train["GroupID"])]
    # val_data   = full_data[full_data["GroupID"].isin(group_val["GroupID"])]
    # test_data  = full_data[full_data["GroupID"].isin(group_test["GroupID"])]

    # print(f"Train rows: {len(train_data)}, Val rows: {len(val_data)}, Test rows: {len(test_data)}")

    # # ---------------- Save CSVs ----------------
    # train_csv_path = os.path.join(output_dir, "train_set.csv")
    # val_csv_path   = os.path.join(output_dir, "val_set.csv")
    # test_csv_path  = os.path.join(output_dir, "test_set.csv")

    train_data.to_csv(train_csv_path, index=False)
    val_data.to_csv(val_csv_path, index=False)
    test_data.to_csv(test_csv_path, index=False)

    print(f"Saved train split to: {train_csv_path}")
    print(f"Saved val split   to: {val_csv_path}")
    print(f"Saved test split  to: {test_csv_path}")
    print("Rows in full_data after filtering:", len(full_data))
    print("Sum of splits:",
        len(train_data) + len(val_data) + len(test_data))

    train_ids = set(train_data["GroupID"])
    val_ids   = set(val_data["GroupID"])
    test_ids  = set(test_data["GroupID"])

    print("GroupIDs in both train and val:", train_ids & val_ids)
    print("GroupIDs in both train and test:", train_ids & test_ids)
    print("GroupIDs in both val and test:", val_ids & test_ids)



    # ---------- Helper to pull paths ----------
    def extract_data(df):
        t1_list    = list(df["imgs"])   # T1 paths
        flair_list = list(df["flair"])  # FLAIR paths
        mask_list  = list(df["mask"])   # binary brain mask paths
        return t1_list, flair_list, mask_list

    t1_train, flair_train, mask_train   = extract_data(train_data)
    t1_val,   flair_val,   mask_val     = extract_data(val_data)
    t1_test,  flair_test,  mask_test    = extract_data(test_data)

    # ---------- Build dicts matching transforms (t1, flair, mask) ----------
    filenames_train = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_train, flair_train, mask_train)
    ]
    filenames_val = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_val, flair_val, mask_val)
    ]
    filenames_test = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_test, flair_test, mask_test)
    ]

    # ---------- CacheDatasets ----------
    ds_train = CacheDataset(
        data=filenames_train,
        transform=train_transforms,
        cache_rate=1.0,     # cache everything
        num_workers=0,
    )
    ds_val = CacheDataset(
        data=filenames_val,
        transform=val_transforms,
        cache_rate=1.0,
        num_workers=0,
    )
    ds_test = CacheDataset(
        data=filenames_test,
        transform=test_transforms,
        cache_rate=1.0,
        num_workers=0,
    )

    # ---------- DataLoaders ----------
    train_loader = ThreadDataLoader(ds_train, num_workers=0, batch_size=2, shuffle=True)
    val_loader   = ThreadDataLoader(ds_val,   num_workers=0, batch_size=2, shuffle=True)
    test_loader  = ThreadDataLoader(ds_test,  num_workers=0, batch_size=1, shuffle=False)

    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader
