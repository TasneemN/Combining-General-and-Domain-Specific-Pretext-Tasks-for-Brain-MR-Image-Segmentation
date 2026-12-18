# testfunction.py for multitask, both modalities in one file.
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
from swinunetr import *
from transforms import *
from load_data import *
from loss import *


# ======================================================================
# T1w
# ======================================================================
def get_core_t1w(m):
    return m.module if hasattr(m, "module") else m


def test_t1w(test_loader, model, directory_name, test_csv):
    device = next(model.parameters()).device

    inpaint_dir = os.path.join(directory_name, "test_results_inpainting")
    age_dir = os.path.join(directory_name, "test_results_age")

    os.makedirs(inpaint_dir, exist_ok=True)
    os.makedirs(age_dir, exist_ok=True)

    best_model_path = os.path.join(directory_name, "best_model.pt")

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        core = get_core_t1w(model)
        core.load_state_dict(checkpoint["state_dict"])
        print("Best model loaded for testing.")
    else:
        print("Best model not found. Using current model.")
        core = get_core_t1w(model)

    model.eval()

    test_df = pd.read_csv(test_csv)

    if "imgs" not in test_df.columns:
        raise ValueError("test_csv must contain a column named 'imgs'.")

    inferer = SlidingWindowInferer(
        roi_size=(128, 128, 128),
        sw_batch_size=3,
        overlap=0.5,
        mode="gaussian",
        device=device,
    )

    inpaint_losses = []
    inpaint_psnr = []
    inpaint_ssim = []
    age_losses = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):

            img = batch["img"].to(device)
            gt_full = batch["groundtruth"].to(device)
            brain_mask = batch["mask"].to(device).float()
            age_loss_mask = batch["age_loss_mask"].to(device).float()
            gt_age = batch["nonnoisyage"].to(device)

            pred_recon = inferer(img, core.forward_recon).float()
            pred_age = inferer(img, core.forward_age).float()

            loss_inp = inpainting_loss_t1w(
                pred_recon,
                gt_full,
                brain_mask,
            )

            loss_age = voxel_mae_loss_t1w(
                pred_age,
                gt_age,
                age_loss_mask,
            )

            mets = inpainting_metrics_t1w(
                pred_recon,
                gt_full,
                brain_mask,
            )

            inpaint_losses.append(loss_inp.item())
            inpaint_psnr.append(mets["psnr"].item())
            inpaint_ssim.append(mets["ssim"].item())
            age_losses.append(loss_age.item())

            wandb.log({
                "test_inpaint/loss_batch": loss_inp.item(),
                "test_inpaint/psnr_batch": mets["psnr"].item(),
                "test_inpaint/ssim_batch": mets["ssim"].item(),
                "test_age/voxel_mae_batch": loss_age.item(),
            })

            if batch_idx >= len(test_df):
                continue

            img_path = test_df.iloc[batch_idx]["imgs"]
            save_filename = os.path.basename(img_path)

            # Save inpainting prediction
            save_path_inpaint = os.path.join(inpaint_dir, save_filename)

            pred_recon_save = pred_recon * brain_mask

            pred_np = (
                pred_recon_save.squeeze()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            nib.save(
                nib.Nifti1Image(pred_np, np.eye(4)),
                save_path_inpaint,
            )

            print(f"[Inpainting] Saved: {save_path_inpaint}")

            # Save age prediction
            save_path_age = os.path.join(age_dir, save_filename)

            pred_age_save = pred_age * age_loss_mask

            pred_age_np = (
                pred_age_save.squeeze()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            nib.save(
                nib.Nifti1Image(pred_age_np, np.eye(4)),
                save_path_age,
            )

            print(f"[Age] Saved: {save_path_age}")

    if len(inpaint_losses) > 0:
        mean_loss = float(np.mean(inpaint_losses))
        std_loss = float(np.std(inpaint_losses))
        mean_psnr = float(np.mean(inpaint_psnr))
        std_psnr = float(np.std(inpaint_psnr))
        mean_ssim = float(np.mean(inpaint_ssim))
        std_ssim = float(np.std(inpaint_ssim))

        print(f"[Inpainting Test] Loss = {mean_loss:.4f} ± {std_loss:.4f}")
        print(f"[Inpainting Test] PSNR = {mean_psnr:.4f} ± {std_psnr:.4f}")
        print(f"[Inpainting Test] SSIM = {mean_ssim:.4f} ± {std_ssim:.4f}")

        wandb.log({
            "test_inpaint/loss_mean": mean_loss,
            "test_inpaint/loss_std": std_loss,
            "test_inpaint/psnr_mean": mean_psnr,
            "test_inpaint/psnr_std": std_psnr,
            "test_inpaint/ssim_mean": mean_ssim,
            "test_inpaint/ssim_std": std_ssim,
        })
    else:
        print("No valid inpainting test batches found.")

    if len(age_losses) > 0:
        average_loss = float(np.mean(age_losses))
        std_test_loss = float(np.std(age_losses))

        print(f"[Age Test] Voxel MAE: {average_loss:.4f} ± {std_test_loss:.4f}")

        wandb.log({
            "test_age/voxel_mae_mean": average_loss,
            "test_age/voxel_mae_std": std_test_loss,
        })
    else:
        print("No valid age test batches found.")

    print("✅ Multitask testing complete.")


# ======================================================================
# T1w+FLAIR
# ======================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_core_t1w_flair(m):
    return m.module if hasattr(m, "module") else m


def test_t1w_flair(test_loader, model, directory_name, test_csv):
    """
    Multitask test:
      - Inpainting (T1w + T2f reconstruction)
      - Voxel-level brain age prediction

    Assumes batch contains:
        t1w_inp, t2f_inp, t1w_gt, t2f_gt,
        age or nonnoisyage, mask, age_loss_mask (optional, if different from mask)
    """

    device = next(model.parameters()).device

    # ---------------------------
    # Output directories
    # ---------------------------
    inpaint_dir = os.path.join(directory_name, "test_results_inpainting")
    age_dir     = os.path.join(directory_name, "test_results_age")
    os.makedirs(inpaint_dir, exist_ok=True)
    os.makedirs(age_dir, exist_ok=True)

    # ---------------------------
    # Load best model
    # ---------------------------
    best_model_path = os.path.join(directory_name, "best_model.pt")
    if os.path.exists(best_model_path):
        ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
        core = get_core_t1w_flair(model)
        core.load_state_dict(ckpt["state_dict"])
        print("✅ Best model loaded for testing.")
    else:
        print("⚠️ Best model not found, using current weights.")

    model.eval()
    core = get_core_t1w_flair(model)

    # ---------------------------
    # Load test CSV
    # ---------------------------
    test_df = pd.read_csv(test_csv)
    if "imgs" not in test_df.columns:
        raise ValueError("test_csv must contain column 'imgs'")

    # ---------------------------
    # Sliding window inferer
    # ---------------------------
    inferer = SlidingWindowInferer(
        roi_size=(128, 128, 128),
        sw_batch_size=3,
        overlap=0.5,
        mode="gaussian",
        device=device,
    )

    # ---------------------------
    # Metrics containers
    # ---------------------------
    inpaint_losses, inpaint_psnr, inpaint_ssim = [], [], []
    age_losses, test_losses = [], []

    # =================================================
    # TEST LOOP
    # =================================================
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):

            if batch_idx >= len(test_df):
                continue

            mask = batch["mask"].to(device).float()
            age_loss_mask = batch["age_loss_mask"].to(device).float()

            img_path = test_df.iloc[batch_idx]["imgs"]
            base = os.path.basename(img_path).replace(".nii.gz", "")

            # =================================================
            # Inpainting head
            # =================================================
            img_inp = torch.cat(
                [batch["t1w_inp"], batch["t2f_inp"]], dim=1
            ).to(device)

            gt_inp = torch.cat(
                [batch["t1w_gt"], batch["t2f_gt"]], dim=1
            ).to(device)

            pred = inferer(img_inp, core.forward_recon).float()

            loss_inp = 0.5 * (
                inpainting_loss_t1w_flair(pred[:, 0:1], gt_inp[:, 0:1], mask) +
                inpainting_loss_t1w_flair(pred[:, 1:2], gt_inp[:, 1:2], mask)
            )

            mets0 = inpainting_metrics_t1w_flair(pred[:, 0:1], gt_inp[:, 0:1], mask)
            mets1 = inpainting_metrics_t1w_flair(pred[:, 1:2], gt_inp[:, 1:2], mask)

            ssim = 0.5 * (mets0["ssim"] + mets1["ssim"])
            psnr = 0.5 * (mets0["psnr"] + mets1["psnr"])

            inpaint_losses.append(loss_inp.item())
            inpaint_ssim.append(ssim.item())
            inpaint_psnr.append(psnr.item())

            wandb.log({
                "test_inpaint/loss_batch": loss_inp.item(),
                "test_inpaint/ssim_batch": ssim.item(),
                "test_inpaint/psnr_batch": psnr.item(),
            })

            pred_masked = pred * mask

            nib.save(
                nib.Nifti1Image(pred_masked[:, 0].cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(inpaint_dir, base + "_t1w.nii.gz"),
            )
            nib.save(
                nib.Nifti1Image(pred_masked[:, 1].cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(inpaint_dir, base + "_t2f.nii.gz"),
            )

            # =================================================
            # Age head
            # =================================================
            gt_age = (
                batch["nonnoisyage"]
                if "nonnoisyage" in batch
                else batch["age"]
            ).to(device)

            img_age = img_inp

            pred_age = inferer(img_age, core.forward_age).float() * age_loss_mask

            loss_age = voxel_mae_loss_t1w_flair(pred_age, gt_age, age_loss_mask)

            age_losses.append(loss_age.item())
            test_losses.append(loss_age.item())

            wandb.log({"test_age/voxel_mae_batch": loss_age.item()})

            nib.save(
                nib.Nifti1Image(pred_age.cpu().numpy().squeeze(), np.eye(4)),
                os.path.join(age_dir, base + "_age.nii.gz"),
            )

    # =================================================
    # FINAL METRICS
    # =================================================
    if len(inpaint_losses) > 0:
        wandb.log({
            "test_inpaint/loss_mean": np.mean(inpaint_losses),
            "test_inpaint/loss_std":  np.std(inpaint_losses),
            "test_inpaint/ssim_mean": np.mean(inpaint_ssim),
            "test_inpaint/psnr_mean": np.mean(inpaint_psnr),
        })

        print(f"[Inpainting] Loss: {np.mean(inpaint_losses):.4f}")

    if len(age_losses) > 0:
        wandb.log({
            "test_age/voxel_mae_mean": np.mean(age_losses),
            "test_age/voxel_mae_std":  np.std(test_losses),
        })

        print(f"[Age] Voxel MAE: {np.mean(age_losses):.4f}")

    print("✅ Multitask testing complete.")
