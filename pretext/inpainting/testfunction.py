# testfunction.py for inpainting, both modalities in one file.
# The first part is the T1w version and the second the T1w+FLAIR version.
# Names end in _t1w or _t1w_flair; main.py calls the version that matches
# `modality:` in the config.


import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
import wandb
from monai.inferers import SlidingWindowInferer
from loss import *
from load_data import *


# ======================================================================
# T1w
# ======================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_t1w(test_loader, model, directory_name, test_csv):
    """
        Evaluate the trained model on a test dataset and save predictions.

    Args:
        test_loader (ThreadDataLoader): DataLoader for the test set.
        model (torch.nn.Module): The trained Swin UNetR model to be evaluated.
        directory_name (str): Path to the directory where test results will be saved.
        test_csv (str): Path to the CSV file containing image paths for the test set.

    Returns:
        None
    """
    device = next(model.parameters()).device
    # Metrics and loss
    psnr_metric = PSNRMetric(max_val=1.0)
    # Ensure 'test_results' is treated as a string
    os.makedirs(os.path.join(directory_name, "test_results"), exist_ok=True)
    results_dir = os.path.join(directory_name, "test_results")


    # Load the best model
    best_model_path = os.path.join(directory_name, "best_model.pt")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        print("Best model loaded for testing.")
    else:
        print("Best model not found. Using current model.")

    model.eval()

   # Load the test CSV to get the image paths
    test_df = pd.read_csv(test_csv)

    # Set up sliding window inferer to handle large input images
    window_size = (128, 128, 128)  # Adjust the size as needed to reduce memory consumption

    overlap = .50
    inferer = SlidingWindowInferer(
        roi_size=window_size,
        sw_batch_size=3,
        overlap=overlap,
        mode='gaussian',  # Gaussian blending mode
        device=device
    )

    total_loss = 0.0  # Variable to accumulate the loss
    total_batches = 0  # Counter for the number of batches
    epoch_psnr_scores = []

    with torch.no_grad():  # Ensure inference is done without gradient tracking
        for batch_idx, batch in enumerate(test_loader):
            img, groundtruth, mask = safe_load_t1w(batch, split="test")  # Ensure to load nonnoisyage
            if img is None or groundtruth is None or mask is None:
                continue

            img_path = test_df.iloc[batch_idx]['imgs']
            save_filename = os.path.basename(img_path)
            save_path = os.path.join(results_dir, save_filename)  # Use results_dir to save
            save_img_path = os.path.join(results_dir, f"{os.path.splitext(save_filename)[0]}_img.nii.gz")
        
            try:
                img, groundtruth, mask = img.to(device), img.to(device), mask.to(device)
                
                #masked_img = img * mask  # Masked input image
                
                # Perform sliding window inference
                pred_img = inferer(img, model)
                
                #loss = ssim_loss_function(pred_img, groundtruth)  # Use nonnoisyage as ground truth
                loss = perceptual_inpainting_loss_function_t1w(pred_img, groundtruth)
                # Update metrics
                psnr_score = psnr_metric(pred_img, groundtruth)
                epoch_psnr_scores.append(psnr_score)
                
                
                
                # Accumulate the loss and count the batch
                total_loss += loss.item()
                total_batches += 1

                # Log evaluation metrics to Weights & Biases
                wandb.log({"Test Loss": loss.item()})
                # wandb.log({
                #    "test_psnr": float(avg_testpsnr) if isinstance(avg_testpsnr, torch.Tensor) else avg_testpsnr,
                # })

                # Save predictions as NIfTI
                pred_img_np = pred_img.squeeze().cpu().numpy()
                
                img_np = img[0].cpu().numpy().squeeze()
                nii_img = nib.Nifti1Image(pred_img_np, np.eye(4))
                nib.save(nib.Nifti1Image(img_np, np.eye(4)), save_img_path)
                nib.save(nii_img, save_path)
                print(f"Test result saved successfully: {save_path}")

            except Exception as e:
                print(f"Error during prediction or saving result: {e}")
        
    # Calculate and log the average loss
    if total_batches > 0:
        average_loss = total_loss / total_batches
        print(f"Average Test Loss: {average_loss}")
        wandb.log({"Average Test Loss": average_loss})
    else:
        print("No valid batches for testing.")
    avg_testpsnr = torch.mean(torch.stack(epoch_psnr_scores)).item() if epoch_psnr_scores else 0
    wandb.log({
   "test_psnr": float(avg_testpsnr) if isinstance(avg_testpsnr, torch.Tensor) else avg_testpsnr,
})

    print(f"PSNR: {avg_testpsnr:.4f}")


def safe_load_t1w(batch, split="train"):
    """
    Safely load data from a batch, handling any exceptions that may occur.

    Args:
        batch (dict): A batch of data from the DataLoader, including "img", "mask", and "age" or "nonnoisyage" keys.
        split (str): Specifies the dataset split ("train" or "test") to load the appropriate age label.

    Returns:
        tuple: Tensors for image, age (or nonnoisy age), and mask. Returns (None, None, None) if loading fails.
    """
    try:
        img = batch.get("img", None).to(device)
        groundtruth = batch.get("img", None).to(device)
        mask = batch.get("mask", None).to(device)
        
        return img, groundtruth, mask
    except (EOFError, OSError, ValueError) as e:
        print(f"Skipping corrupted file {batch['img_meta_dict']['filename_or_obj']}: {e}")
        return None, None, None


# ======================================================================
# T1w+FLAIR
# ======================================================================
def test_t1w_flair(test_loader, model, directory_name, test_csv):
    """
    Evaluate the trained model on a test dataset and save predictions.

    Assumes:
        - batch["img"]         : masked bimodal input  (B, 2, D, H, W)   [0=T1, 1=FLAIR]
        - batch["groundtruth"] : clean bimodal target  (B, 2, D, H, W)
        - batch["mask"]        : binary mask (B, 1 or 2, D, H, W)
        - test_csv has columns: 'imgs' (T1 path), 'flair' (FLAIR path)
    """
    model.to(device)
    model.eval()

    results_dir = os.path.join(directory_name, "test_results")
    os.makedirs(results_dir, exist_ok=True)

    # Load best model
    best_model_path = os.path.join(directory_name, "best_model.pt")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print("Best model loaded for testing.")
    else:
        print("Best model not found. Using current model.")

    # CSV
    test_df = pd.read_csv(test_csv)

    # Sliding window inferer
    window_size = (128, 128, 128)
    overlap = 0.5
    inferer = SlidingWindowInferer(
        roi_size=window_size,
        sw_batch_size=3,
        overlap=overlap,
        mode="gaussian",
        device=device,
    )

    total_loss = 0.0
    total_batches = 0
    epoch_psnr_scores = []
    epoch_ssim_scores = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            img, groundtruth, mask = safe_load_t1w_flair(batch)
            if img is None:
                continue

            # Paths for T1 and FLAIR
            img_path = test_df.iloc[batch_idx]["imgs"]   # T1
            flair_path = test_df.iloc[batch_idx]["flair"]  # FLAIR
            base_name = os.path.basename(img_path).replace(".nii.gz", "")

            try:
                img = img.to(device)
                groundtruth = groundtruth.to(device)

                # Inference
                pred_img = inferer(img, model)  # (B, 2, D, H, W)

                # Loss
                loss = perceptual_inpainting_loss_function_t1w_flair(pred_img, groundtruth)

                # Metrics
                metrics = compute_bimodal_metrics_t1w_flair(pred_img, groundtruth)
                epoch_psnr_scores.append(metrics["psnr_mean"])
                epoch_ssim_scores.append(metrics["ssim_mean"])

                total_loss += loss.item()
                total_batches += 1

                wandb.log({"Test Loss": loss.item()})

                # ---------- Save predictions for BOTH modalities ----------
                # Extract for first sample in batch
                # Channel 0 = T1, channel 1 = FLAIR
                pred_t1_np    = pred_img[0, 0].cpu().numpy()
                pred_flair_np = pred_img[0, 1].cpu().numpy()

                img_t1_np     = img[0, 0].cpu().numpy()
                img_flair_np  = img[0, 1].cpu().numpy()

                gt_t1_np      = groundtruth[0, 0].cpu().numpy()
                gt_flair_np   = groundtruth[0, 1].cpu().numpy()

                # Load affines (if your FLAIR is registered to T1, you *could* reuse T1 affine for all)
                affine_t1 = nib.load(img_path).affine
                try:
                    affine_flair = nib.load(flair_path).affine
                except Exception:
                    # Fallback: use T1 affine for FLAIR too
                    affine_flair = affine_t1

                # ---- T1 files ----
                save_img_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_img_T1.nii.gz"
                )
                save_pred_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_pred_T1.nii.gz"
                )
                save_gt_t1_path = os.path.join(
                    results_dir, f"{base_name}_test_gt_T1.nii.gz"
                )

                nib.save(nib.Nifti1Image(img_t1_np, affine_t1),  save_img_t1_path)
                nib.save(nib.Nifti1Image(pred_t1_np, affine_t1), save_pred_t1_path)
                nib.save(nib.Nifti1Image(gt_t1_np, affine_t1),   save_gt_t1_path)

                # ---- FLAIR files ----
                save_img_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_img_FLAIR.nii.gz"
                )
                save_pred_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_pred_FLAIR.nii.gz"
                )
                save_gt_flair_path = os.path.join(
                    results_dir, f"{base_name}_test_gt_FLAIR.nii.gz"
                )

                nib.save(nib.Nifti1Image(img_flair_np, affine_flair),  save_img_flair_path)
                nib.save(nib.Nifti1Image(pred_flair_np, affine_flair), save_pred_flair_path)
                nib.save(nib.Nifti1Image(gt_flair_np, affine_flair),   save_gt_flair_path)

                print(
                    f"Saved T1+FLAIR test volumes for {base_name}:\n"
                    f"  T1   -> {save_img_t1_path}, {save_gt_t1_path}, {save_pred_t1_path}\n"
                    f"  FLAIR-> {save_img_flair_path}, {save_gt_flair_path}, {save_pred_flair_path}"
                )

            except Exception as e:
                print(f"Error during prediction or saving result for batch {batch_idx}: {e}")

    # ----- Aggregate metrics -----
    if total_batches > 0:
        average_loss = total_loss / total_batches
        print(f"Average Test Loss: {average_loss}")
        wandb.log({"Average Test Loss": average_loss})
    else:
        print("No valid batches for testing.")
        average_loss = float("nan")

    avg_test_psnr = float(np.mean(epoch_psnr_scores)) if epoch_psnr_scores else 0.0
    avg_test_ssim = float(np.mean(epoch_ssim_scores)) if epoch_ssim_scores else 0.0

    wandb.log(
        {
            "test_psnr_mean": avg_test_psnr,
            "test_ssim_mean": avg_test_ssim,
        }
    )

    print(f"Test PSNR (mean): {avg_test_psnr:.4f}")
    print(f"Test SSIM (mean): {avg_test_ssim:.4f}")


def safe_load_t1w_flair(batch):
    """
    Expects keys: "img", "groundtruth", "mask".
    """
    try:
        img = batch["img"].to(device)               # masked bimodal input
        groundtruth = batch["groundtruth"].to(device)  # clean bimodal target
        mask = batch["mask"].to(device)
        return img, groundtruth, mask
    except (EOFError, OSError, ValueError, KeyError) as e:
        meta = batch.get("img_meta_dict", {})
        fname = meta.get("filename_or_obj", "unknown_file")
        print(f"Skipping corrupted file {fname}: {e}")
        return None, None, None
