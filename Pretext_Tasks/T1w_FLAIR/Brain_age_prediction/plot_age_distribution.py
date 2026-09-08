# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import os
# import re

# # Load data and split it manually
# def plot_age_distribution(data, set_name, save_path):
#     """
#     Plot the distribution of age groups, sex, and dataset origin for the given dataset.

#     Args:
#         data (DataFrame): The dataset to analyze.
#         set_name (str): Name of the dataset split (e.g., "Training Set").
#         save_path (str): Path to save the resulting plot.
#     """
#     # Group by the new age group, sex, and dataset
#     grouped_data = data.groupby(['AgeGroup', 'Sex', 'Prefix'], observed=False).size().reset_index(name='Count')

#     # Pivot for easier plotting
#     pivot_data = grouped_data.pivot_table(index=['AgeGroup', 'Sex'], columns='Prefix', values='Count', fill_value=0, observed=False)

#     # Calculate total counts for each AgeGroup (across all sexes and datasets)
#     total_counts = pivot_data.sum(axis=1)

#     # Plotting
#     fig, ax = plt.subplots(figsize=(12, 6))
    
#     pivot_data.plot(kind='bar', stacked=True, ax=ax)

#     # Add titles and labels
#     ax.set_title(f'Number of Samples by Age Group, Sex, and Dataset ({set_name})', fontsize=14)
#     ax.set_xlabel('Age Group and Sex', fontsize=12)
#     ax.set_ylabel('Number of Samples', fontsize=12)

#     # Adjust the y-axis limit to ensure all annotations are visible
#     y_padding = max(total_counts) * 0.1  # Add 10% padding
#     ax.set_ylim(0, max(total_counts) + y_padding)

#     ax.set_xticks(ticks=np.arange(len(pivot_data.index)))
#     ax.set_xticklabels([f"{age}-{sex}" for age, sex in pivot_data.index], rotation=45, ha='right', fontsize=10)
#     ax.legend(title='Dataset Origin', fontsize=10)

#     # Add annotations for total number of samples above each column
#     for i, total in enumerate(total_counts):
#         ax.text(
#             x=i,  # Center of the column
#             y=total + (y_padding * 0.1),  # Slightly above the column with padding
#             s=f"{int(total)}",  # Total count as text
#             ha='center',  # Center alignment
#             va='bottom',  # Bottom alignment
#             fontsize=10  # Font size
#         )

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300)
#     plt.close()
import nibabel as nib
import numpy as np
import pandas as pd

csv_path = "/home/tasneem4/projects/def-rmsouza/tasneem4/subcorticalsegmentation/subcorticalage_10_1_bs8/train_set.csv"

df = pd.read_csv(csv_path)

all_labels = set()

for seg_path in df["seg"]:
    img = nib.load(seg_path)
    data = np.asanyarray(img.dataobj)

    labels = np.unique(data)
    all_labels.update(labels.tolist())

    print(
        seg_path,
        "min =", data.min(),
        "max =", data.max(),
        "labels =", labels
    )

print("\nALL LABEL VALUES:")
print(sorted(all_labels))
print("Number of unique labels:", len(all_labels))