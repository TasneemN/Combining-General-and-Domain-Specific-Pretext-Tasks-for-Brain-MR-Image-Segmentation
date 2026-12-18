# Data loading for brain age, both modalities.
# load_data_t1w       = T1w data (multi-site T1w set)
# load_data_t1w_flair = T1w+FLAIR data (CNS set, scans of one subject kept in
#                       the same split)
# main.py calls the one that matches the modality in the config.
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader
from plot_age_distribution import *
from transforms import *


# ======================================================================
# T1w
# ======================================================================
def load_data_t1w(test_set_path="/path/to/perfectdataset/test.csv", full_data_path="/path/to/perfectdataset/matched_files.csv"):
    """
    Load and split the dataset into training, validation, and test sets, and configure DataLoaders for each.

    Args:
        test_set_path (str): Path to save the test CSV file if not already present.

    Returns:
        tuple: CacheDatasets and DataLoaders for training, validation, and testing splits.
    """
    # Load the CSV file containing the full dataset
    full_data = pd.read_csv(full_data_path)
    # Print all columns to ensure "nonnoisyage" is there
    print(full_data.columns.tolist())

    # Check the first few rows to ensure data integrity
    print(full_data.head())
    
    # Extract columns directly from the CSV
    full_data['Prefix'] = full_data['ID']  # Assume 'ID' column corresponds to the prefix
    full_data['chronological_age'] = full_data['chronological_age']  # Chronological age already exists
    full_data['Sex'] = full_data['Sex']  # Sex information already exists

    # Debugging: Verify extracted details
    print("First few rows after loading details from CSV:")
    print(full_data.head())

    # Add the SexGroup column
    full_data['SexGroup'] = full_data['Sex'].map({'M': 'Male', 'F': 'Female'})

    # Define age ranges for stratification based on chronological age
    bins = [18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    labels = ['18-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50', '50-55', '55-60', '60-65', '65-70', '70-75', '75-80']
    # Create age groups for stratification
    full_data['AgeGroup'] = pd.cut(full_data['chronological_age'], bins=bins, labels=labels, right=False)

    # Create a stratification column combining Sex and AgeGroup
    full_data['StratifyGroup'] = full_data['Sex'] + "_" + full_data['AgeGroup'].astype(str)

    # Debugging: Check for NaN values in StratifyGroup
    print("Checking for NaN in StratifyGroup:")
    print(full_data['StratifyGroup'].isnull().sum())

    # Debugging: Check the unique StratifyGroup values
    print(f"Unique StratifyGroup values:\n{full_data['StratifyGroup'].unique()}")
    # Plot distribution for the full dataset
    plot_age_distribution(full_data, "Full Dataset", "full_dataset_distribution.png")
    # Filter out rows where AgeGroup is NaN
    full_data = full_data[~full_data['AgeGroup'].isnull()]
    # Debugging: Check remaining unique StratifyGroup values
    print(f"Unique StratifyGroup values after filtering:\n{full_data['StratifyGroup'].unique()}")

    try:
        # Step 1: Split the data into 85% (train_val_data) and 15% (test_data)
        train_val_data, test_data = train_test_split(
            full_data,
            test_size=0.15,  # 15% for test set
            stratify=full_data['StratifyGroup'],  # Stratify based on the combined column
            random_state=42
        )

        # Step 2: Split the 85% train_val_data into 60% train and 25% validation
        train_data, val_data = train_test_split(
            train_val_data,
            test_size=0.2941,  # This ensures validation set is 25% of the entire dataset
            stratify=train_val_data['StratifyGroup'],  # Stratify again
            random_state=42
        )
    except Exception as e:
               print(f"Error during train_test_split: {e}")
               print("Distribution of StratifyGroup before split:")
               print(full_data['StratifyGroup'].value_counts())
               raise 


    # Save the test set to a file if necessary
    if not os.path.exists(test_set_path):
        test_data.to_csv(test_set_path, index=False)
        print(f"Test set saved to {test_set_path}")

    # Plot distribution for each split
    plot_age_distribution(train_data, "Training Set", "train_distribution.png")
    plot_age_distribution(val_data, "Validation Set", "validation_distribution.png")
    plot_age_distribution(test_data, "Test Set", "test_distribution.png")

    # Function to extract data from the dataframes
    def extract_data(data):
        imgs_list = list(data['imgs'])
        voxel_age = list(data['age'])  # Use voxel-level age for model input
        nonnoisyvoxel_age = list(data['nonnoisyage'])
        mask = list(data['mask'])
        return imgs_list, voxel_age, nonnoisyvoxel_age, mask
    
    # Extract data for each split
    imgs_list_train, voxel_age_train, nonnoisyvoxel_age_train, mask_train = extract_data(train_data)
    imgs_list_val, voxel_age_val, nonnoisyvoxel_age_val, mask_val = extract_data(val_data)
    imgs_list_test, voxel_age_test, nonnoisyvoxel_age_test, mask_test = extract_data(test_data)

    # Create lists of dictionaries for each split, using voxel-level age for model input
    filenames_train = [{"img": x, "age": y, "mask": z} for (x, y, z) in zip(imgs_list_train, voxel_age_train, mask_train)]
    filenames_val = [{"img": x, "nonnoisyage": y, "mask": z} for (x, y, z) in zip(imgs_list_val,  nonnoisyvoxel_age_val, mask_val)]
    filenames_test = [{"img": x, "nonnoisyage": y, "mask": z} for (x, y, z) in zip(imgs_list_test, nonnoisyvoxel_age_test, mask_test)]

    # Create CacheDataset objects
    ds_train = CacheDataset(data=filenames_train, transform=train_transforms_t1w, cache_rate=1.0, num_workers=4)
    ds_val = CacheDataset(data=filenames_val, transform=val_transforms_t1w, cache_rate=1.0, num_workers=4)
    ds_test = CacheDataset(data=filenames_test, transform=test_transforms_t1w, cache_rate=1.0, num_workers=4)

    # Create DataLoader objects
    train_loader = ThreadDataLoader(ds_train, num_workers=3, batch_size=2, shuffle=True)
    val_loader = ThreadDataLoader(ds_val, num_workers=3, batch_size=2, shuffle=True)
    test_loader = ThreadDataLoader(ds_test, num_workers=3, batch_size=1, shuffle=False)

    # Return Datasets and DataLoaders
    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader


# ======================================================================
# T1w+FLAIR
# ======================================================================
def load_data_t1w_flair(
    output_dir,
    Full_Data,
    test_set_path="test_set.csv",  # now basically unused, you can remove later
):
    """
    Load and split the dataset into training (70%), validation (20%), and test (10%) sets,
    with stratification by sex and age group, AND ensuring that all scans from the same
    base subject (e.g. NORM101A/NORM101B) are in the same split.

    Assumes CSV has columns:
        imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex
    """

    # ---------- Load CSV ----------
    csv_path = Full_Data
    full_data = pd.read_csv(csv_path)
    print("Columns in CSV:", full_data.columns.tolist())
    print("First rows of raw data:")
    print(full_data.head())

    # Map to internal names
    full_data["Prefix"] = full_data["SubjectID"]
    full_data["chronological_age"] = full_data["Age"]

    # For plotting sex groups if needed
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
    print(f"Filtered out {before - after} subjects outside 20–80 years.")
    print("Rows in full_data after filtering:", len(full_data))

    # Stratify group: Sex + AgeGroup
    full_data["StratifyGroup"] = full_data["Sex"] + "_" + full_data["AgeGroup"].astype(str)
    print("Unique StratifyGroup values:")
    print(full_data["StratifyGroup"].unique())

    # ---------- Define GroupID so A/B stay together ----------
    # Example: NORM101A, NORM101B -> GroupID = "NORM101"
    # Assumes last character is the A/B/etc. flag.
    full_data["GroupID"] = full_data["SubjectID"].str.extract(r"^(.*\d)")[0]


    # Plot distribution for the (filtered) full dataset
    plot_age_distribution(full_data, "Full Dataset (20–90)", "full_dataset_distribution.png")

    # ---------- Group-level Train / Val / Test split (70 / 20 / 10) ----------
    from sklearn.model_selection import train_test_split

    # One row per GroupID for splitting

    # ONE row per GroupID, with a single representative StratifyGroup
    group_df = (
        full_data
        .groupby("GroupID")["StratifyGroup"]
        .agg(lambda x: x.mode().iat[0] if not x.mode().empty else x.iloc[0])
        .reset_index()
    )


    try:
        # 10% of groups -> test
        group_train_val, group_test = train_test_split(
            group_df,
            test_size=0.10,
            stratify=group_df["StratifyGroup"],
            random_state=42,
        )

        # Remaining 90% of groups -> train (70%) + val (20% total)
        val_fraction_of_remaining = 0.20 / 0.90  # ≈ 0.2222

        group_train, group_val = train_test_split(
            group_train_val,
            test_size=val_fraction_of_remaining,
            stratify=group_train_val["StratifyGroup"],
            random_state=42,
        )

        # Map group splits back to full_data
        train_data = full_data[full_data["GroupID"].isin(group_train["GroupID"])]
        val_data   = full_data[full_data["GroupID"].isin(group_val["GroupID"])]
        test_data  = full_data[full_data["GroupID"].isin(group_test["GroupID"])]

    except Exception as e:
        print(f"Error during group-wise train_test_split: {e}")
        print("StratifyGroup counts (group level):")
        print(group_df["StratifyGroup"].value_counts())
        raise
    print(f"Train rows: {len(train_data)}, Val rows: {len(val_data)}, Test rows: {len(test_data)}")
    print("Sum of splits:", len(train_data) + len(val_data) + len(test_data))
    print("Rows in full_data after filtering:", len(full_data))
    print("Sum of splits:", len(train_data) + len(val_data) + len(test_data))

    # Check for overlapping GroupIDs
    train_ids = set(train_data["GroupID"])
    val_ids   = set(val_data["GroupID"])
    test_ids  = set(test_data["GroupID"])

    print("GroupIDs in both train and val:", train_ids & val_ids)
    print("GroupIDs in both train and test:", train_ids & test_ids)
    print("GroupIDs in both val and test:", val_ids & test_ids)

    # (Optional) Check overlaps by SubjectID or image path:
    train_subj = set(train_data["SubjectID"])
    val_subj   = set(val_data["SubjectID"])
    test_subj  = set(test_data["SubjectID"])

    print("SubjectIDs in both train and val:", train_subj & val_subj)
    print("SubjectIDs in both train and test:", train_subj & test_subj)
    print("SubjectIDs in both val and test:", val_subj & test_subj)

    # ---------------------------
    # SAVE TRAIN / VAL / TEST CSVs
    # ---------------------------
    os.makedirs(output_dir, exist_ok=True)
    train_csv_path = os.path.join(output_dir, "train_set.csv")
    val_csv_path   = os.path.join(output_dir, "val_set.csv")
    test_csv_path  = os.path.join(output_dir, "test_set.csv")

    train_data.to_csv(train_csv_path, index=False)
    val_data.to_csv(val_csv_path, index=False)
    test_data.to_csv(test_csv_path, index=False)

    print(f"Saved train split to: {train_csv_path}")
    print(f"Saved val split   to: {val_csv_path}")
    print(f"Saved test split  to: {test_csv_path}")

    # Plot distributions for splits
    plot_age_distribution(train_data, "Training Set", "train_distribution.png")
    plot_age_distribution(val_data, "Validation Set", "validation_distribution.png")
    plot_age_distribution(test_data, "Test Set", "test_distribution.png")

    # ---------- Helper to pull paths & voxel-wise ages ----------
    def extract_data(df):
        imgs_list = list(df["imgs"])            # T1w
        flair_list = list(df["flair"])          # FLAIR
        noisy_age = list(df["noisyage"])        # voxel-wise noisy age
        nonnoisy_age = list(df["nonnoisyage"])  # voxel-wise clean age
        mask_list = list(df["mask"])
        return imgs_list, flair_list, noisy_age, nonnoisy_age, mask_list

    # Extract for each split
    (
        imgs_list_train,
        flair_list_train,
        noisy_age_train,
        nonnoisy_age_train,   # not used but kept for symmetry
        mask_train,
    ) = extract_data(train_data)

    (
        imgs_list_val,
        flair_list_val,
        noisy_age_val,        # not used for val
        nonnoisy_age_val,
        mask_val,
    ) = extract_data(val_data)

    (
        imgs_list_test,
        flair_list_test,
        noisy_age_test,       # not used for test
        nonnoisy_age_test,
        mask_test,
    ) = extract_data(test_data)

    # ---------- Build filename dicts to match transforms ----------
    # TRAIN: use noisy voxel-wise age as "noisyage"
    filenames_train = [
        {"img": img_p, "flair": flair_p, "noisyage": age_p, "mask": mask_p}
        for img_p, flair_p, age_p, mask_p in zip(
            imgs_list_train, flair_list_train, noisy_age_train, mask_train
        )
    ]

    # VAL: use clean voxel-wise age as "nonnoisyage"
    filenames_val = [
        {"img": img_p, "flair": flair_p, "nonnoisyage": age_p, "mask": mask_p}
        for img_p, flair_p, age_p, mask_p in zip(
            imgs_list_val, flair_list_val, nonnoisy_age_val, mask_val
        )
    ]

    # TEST: same as val
    filenames_test = [
        {"img": img_p, "flair": flair_p, "nonnoisyage": age_p, "mask": mask_p}
        for img_p, flair_p, age_p, mask_p in zip(
            imgs_list_test, flair_list_test, nonnoisy_age_test, mask_test
        )
    ]

    # ---------- CacheDatasets ----------
    ds_train = CacheDataset(
        data=filenames_train,
        transform=train_transforms_t1w_flair,
        cache_rate=1.0,
        num_workers=0,
    )
    ds_val = CacheDataset(
        data=filenames_val,
        transform=val_transforms_t1w_flair,
        cache_rate=1.0,
        num_workers=0,
    )
    ds_test = CacheDataset(
        data=filenames_test,
        transform=test_transforms_t1w_flair,
        cache_rate=1.0,
        num_workers=0,
    )

    # ---------- DataLoaders ----------
    train_loader = ThreadDataLoader(ds_train, num_workers=0, batch_size=2, shuffle=True)
    val_loader   = ThreadDataLoader(ds_val, num_workers=0, batch_size=2, shuffle=True)
    test_loader  = ThreadDataLoader(ds_test, num_workers=0, batch_size=1, shuffle=False)

    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader
