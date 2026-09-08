import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
import wandb
from monai.inferers import SlidingWindowInferer
from swinunetr import *
from transforms import (
    test_transforms_multitask,
)
from load_data import *


from loss import inpainting_loss, inpainting_metrics, voxel_mae_loss


def get_core(m):
    return m.module if hasattr(m, "module") else m


def test(test_loader, model, directory_name, test_csv):
    device = next(model.parameters()).device

    inpaint_dir = os.path.join(directory_name, "test_results_inpainting")
    age_dir = os.path.join(directory_name, "test_results_age")

    os.makedirs(inpaint_dir, exist_ok=True)
    os.makedirs(age_dir, exist_ok=True)

    best_model_path = os.path.join(directory_name, "best_model.pt")

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        core = get_core(model)
        core.load_state_dict(checkpoint["state_dict"])
        print("Best model loaded for testing.")
    else:
        print("Best model not found. Using current model.")
        core = get_core(model)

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

            loss_inp = inpainting_loss(
                pred_recon,
                gt_full,
                brain_mask,
            )

            loss_age = voxel_mae_loss(
                pred_age,
                gt_age,
                age_loss_mask,
            )

            mets = inpainting_metrics(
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