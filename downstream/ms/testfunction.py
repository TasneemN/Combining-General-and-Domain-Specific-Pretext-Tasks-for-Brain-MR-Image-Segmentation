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
from load_data import *

########################################test function#########################

def _wb_log(d):
    if getattr(wandb, "run", None) is not None:
        try:
            wandb.log(d)
        except Exception:
            pass


@torch.no_grad()
def test(
    test_loader,
    model,
    directory_name,
    test_csv,
    roi_size=(128, 128, 128),
    sw_batch_size=1,
    overlap=0.5,
):
    """
    Whole-volume sliding-window test for multi-class segmentation.

    Saves ALL test outputs:
      - *_img.nii.gz  (the input tensor saved back as nifti using affine from CSV image path)
      - *_gt.nii.gz   (ground-truth label map)
      - *_pred.nii.gz (argmax prediction label map)

    Metrics:
      - Dice per class
      - HD95 per class
      - SSIM on one-hot maps
    """
    device = next(model.parameters()).device
    model.eval()

    results_dir = os.path.join(directory_name, "test_resultsoutofDomain")
    os.makedirs(results_dir, exist_ok=True)

    # ---- Load best model (optional) ----
    best_model_path = os.path.join(directory_name, "best_model.pth")
    if os.path.exists(best_model_path):
        ckpt = torch.load(best_model_path, map_location=device)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)
        print("✅ Best model loaded for testing.", flush=True)
    else:
        print("⚠️ Best model not found. Using current model.", flush=True)

    # ---- Load CSV ----
    df = pd.read_csv(test_csv)


    # image path column: 'img' or 'imgs'
    img_col = "img" if "img" in df.columns else ("imgs" if "imgs" in df.columns else None)
    if img_col is None:
        raise ValueError("test_csv must contain an 'img' or 'imgs' column with file paths.")

    # seg path column must exist if you want to name GT files consistently
    if "seg" not in df.columns:
        raise ValueError("test_csv must contain a 'seg' column with GT seg file paths.")

    df[img_col] = df[img_col].astype(str)
    df["seg"] = df["seg"].astype(str)

    # ---- Sliding-window inferer ----
    inferer = SlidingWindowInferer(
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        mode="gaussian",
    )

    # ---- Loss ----
    # loss_fn = DiceCELoss(
    #     to_onehot_y=True,
    #     softmax=True,
    #     include_background=False,
    # )
    loss_fn = DiceLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=True,
    )
    # ---- Metrics (per-class outputs) ----
    dice_metric = DiceMetric(
        include_background=False,
        reduction=MetricReduction.MEAN_BATCH,  # returns per-class (and possibly per-batch)
        get_not_nans=True,
    )

    hd95_metric = HausdorffDistanceMetric(
        include_background=False,
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
        percentile=95,
    )

    ssim_metric = SSIMMetric(
        spatial_dims=3,
        data_range=1.0,
        win_size=11,
        kernel_sigma=1.5,
        reduction="mean",
        get_not_nans=False,
    )

    post_pred = None
    post_label = None

    losses = []
    ssims = []
    sample_dice_scores = []
    sample_indices = []
    # IMPORTANT: reset ONCE (not inside the loop)
    dice_metric.reset()
    hd95_metric.reset()

    global_idx = 0  # must match test_loader order; ensure shuffle=False

    for bidx, batch in enumerate(test_loader):
        x = batch["img"].to(device)             # (B, C_in, H, W, D)
        y = batch["seg"].to(device).long()      # (B, 1, H, W, D)

        logits = inferer(x, model)              # (B, C, H, W, D)

        # init post transforms after we know num_classes
        if post_pred is None or post_label is None:
            num_classes = int(logits.shape[1])
            post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
            post_label = AsDiscrete(to_onehot=num_classes)

        # loss
        loss_t = loss_fn(logits, y)
        loss_scalar = float(loss_t.detach().cpu().item())
        losses.append(loss_scalar)

        # metrics update
        y_list = decollate_batch(y)
        p_list = decollate_batch(logits)

        y_proc = [post_label(yy) for yy in y_list]
        p_proc = [post_pred(pp) for pp in p_list]
        #####plot sample-wise dice scores for first 100 samples (not averaged over batch)#####
        sample_dice_metric = DiceMetric(
            include_background=False,
            reduction=MetricReduction.MEAN_BATCH,
            get_not_nans=True,
        )
        sample_dice_metric(y_pred=p_proc, y=y_proc)
        sample_dice_out = sample_dice_metric.aggregate()
        sample_dice_t = sample_dice_out[0] if isinstance(sample_dice_out, tuple) else sample_dice_out
        sample_dice_value = float(sample_dice_t.mean().detach().cpu().item())
        sample_dice_scores.append(sample_dice_value)
        sample_indices.append(len(sample_indices) + 1)
        sample_dice_metric.reset()
        ################
        dice_metric(y_pred=p_proc, y=y_proc)
        hd95_metric(y_pred=p_proc, y=y_proc)

        # SSIM
        p_oh = torch.stack(p_proc).float()
        y_oh = torch.stack(y_proc).float()
        ssim_val = ssim_metric(p_oh, y_oh)
        ssims.append(float(ssim_val.mean().detach().cpu().item()))

        # ---- Save ALL results for each item in batch ----
        B = x.shape[0]
        for i in range(B):
            if global_idx >= len(df):
                break

            img_path = df.iloc[global_idx][img_col]
            seg_path = df.iloc[global_idx]["seg"]
            global_idx += 1

            # base names
            base_img = os.path.basename(str(img_path))
            if base_img.endswith(".nii.gz"):
                base_img = base_img[:-7]
            elif base_img.endswith(".nii"):
                base_img = base_img[:-4]
            else:
                base_img = os.path.splitext(base_img)[0]

            base_seg = os.path.basename(str(seg_path))
            if base_seg.endswith(".nii.gz"):
                base_seg = base_seg[:-7]
            elif base_seg.endswith(".nii"):
                base_seg = base_seg[:-4]
            else:
                base_seg = os.path.splitext(base_seg)[0]

            # affine/header from original image
            orig_nii = nib.load(img_path)
            affine, header = orig_nii.affine, orig_nii.header

            # save input image tensor (first modality or full multi-channel?)
            # Here: save FIRST channel only, to keep it a standard 3D volume.
            img_np = x[i, 0].detach().cpu().numpy().astype(np.float32)

            # save GT label map and prediction label map
            gt_lbl = y[i].detach().cpu().numpy().squeeze().astype(np.int16)
            pred_lbl = torch.argmax(logits[i], dim=0).detach().cpu().numpy().astype(np.int16)

            save_img_path  = os.path.join(results_dir, f"{base_img}_img.nii.gz")
            save_gt_path   = os.path.join(results_dir, f"{base_seg}_gt.nii.gz")
            save_pred_path = os.path.join(results_dir, f"{base_img}_pred.nii.gz")

            nib.save(nib.Nifti1Image(img_np, affine, header=header), save_img_path)
            nib.save(nib.Nifti1Image(gt_lbl, affine, header=header), save_gt_path)
            nib.save(nib.Nifti1Image(pred_lbl, affine, header=header), save_pred_path)

        if bidx < 100:
            print(f"[Test] Batch {bidx}: Loss={loss_scalar:.4f}, Dice={sample_dice_value:.4f}, SSIM(onehot)={ssims[-1]:.4f}", flush=True)


    # ---- Aggregate metrics ----
    avg_loss = float(np.mean(losses)) if losses else 0.0
    avg_ssim = float(np.mean(ssims)) if ssims else 0.0

    dice_out = dice_metric.aggregate()
    dice_per_class = dice_out[0] if isinstance(dice_out, tuple) else dice_out
    dice_per_class = dice_per_class.detach().cpu()
    if dice_per_class.ndim == 2:  # (B, C) -> mean over batch dimension
        dice_per_class = dice_per_class.mean(0)

    hd_out = hd95_metric.aggregate()
    hd_per_class = hd_out[0] if isinstance(hd_out, tuple) else hd_out
    hd_per_class = hd_per_class.detach().cpu()
    if hd_per_class.ndim == 2:
        hd_per_class = hd_per_class.mean(0)

    C = int(dice_per_class.numel())
    avg_dice = float(dice_per_class.mean().item()) if C > 0 else 0.0
    avg_hd95 = float(hd_per_class.mean().item()) if hd_per_class.numel() > 0 else 0.0

    dice_str = " | ".join([f"Dice(c{i})={dice_per_class[i].item():.4f}" for i in range(C)])
    hd_str   = " | ".join([f"HD95(c{i})={hd_per_class[i].item():.4f}" for i in range(C)])

    print(
        f"Average Test DiceCE Loss: {avg_loss:.6f}, "
        f"Average Dice(mean): {avg_dice:.4f}, {dice_str}, "
        f"Average HD95(mean): {avg_hd95:.4f}, {hd_str}, "
        f"Average SSIM(onehot): {avg_ssim:.4f}",
        flush=True,
    )
    plt.figure(figsize=(10, 6))
    plt.plot(sample_indices, sample_dice_scores, linewidth=2, label="Sample Dice Score")
    plt.xlabel("Sample Index", fontsize=12)
    plt.ylabel("Dice Score", fontsize=12)
    plt.title("Sample-wise Dice Score on Test Set", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(directory_name, "test_sample_dice_scores.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(sample_indices, losses, linewidth=2, label="Sample Dice Loss")
    plt.xlabel("Sample Index", fontsize=12)
    plt.ylabel("Dice Loss", fontsize=12)
    plt.title("Sample-wise Dice Loss on Test Set", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(directory_name, "test_sample_dice_loss.png"), dpi=150, bbox_inches="tight")
    plt.close()

    _wb_log({
        "test/avg_loss_dicece": avg_loss,
        "test/avg_dice_mean": avg_dice,
        "test/avg_hd95_mean": avg_hd95,
        "test/avg_ssim_onehot": avg_ssim,
        **{f"test/dice_class{i}": float(dice_per_class[i].item()) for i in range(C)},
        **{f"test/hd95_class{i}": float(hd_per_class[i].item()) for i in range(C)},
        "test/num_samples": int(global_idx),
        "test/num_batches": int(len(losses)),
    })

    print(f"✅ Saved {global_idx} test cases into: {results_dir}", flush=True)
    print(f"✅ Saved test Dice curve: {os.path.join(directory_name, 'test_sample_dice_scores.png')}", flush=True)
    print(f"✅ Saved test Dice-loss curve: {os.path.join(directory_name, 'test_sample_dice_loss.png')}", flush=True)
    print("Testing complete.", flush=True)

