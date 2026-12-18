# loss.py for inpainting, both modalities in one file.
# The first part is the T1w version and the second the T1w+FLAIR version.
# Names end in _t1w or _t1w_flair; main.py calls the version that matches
# `modality:` in the config.


import torch
from monai.losses import SSIMLoss
from monai.metrics import SSIMMetric
import torch.nn as nn
from monai.metrics import SSIMMetric, PSNRMetric
from monai.losses import PerceptualLoss


# ---- shared by both modalities ----
# Device, SSIM and PSNR metrics, and the AlexNet perceptual loss
# (pretrained=True, is_fake_3d=True, frozen, eval mode), used by both versions.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================================
#   SSIM & PSNR METRICS
# ================================
ssim_metric = SSIMMetric(
    spatial_dims=3,      # 3D images
    win_size=11,
    data_range=1.0,
    kernel_type="gaussian",
    kernel_sigma=1.5,
    k1=0.01,
    k2=0.03,
    reduction="mean",
)

psnr_metric = PSNRMetric(
    max_val=1.0,         # for [0,1] normalized images
    reduction="mean",    # mean across batch
    get_not_nans=False,
)

#  Initialize MSE Loss (Pixel-wise loss)
mse_loss_fn = nn.MSELoss(reduction='mean').to(device)

# ================================
#   PERCEPTUAL LOSS (AlexNet 3D)
# ================================
perceptual_loss_fn = PerceptualLoss(
    spatial_dims=3,        # 3D volumes
    network_type="alex",   # AlexNet backbone
    pretrained=True,       # use pretrained ImageNet weights
    is_fake_3d=True,       # 2.5D trick for 3D
).to(device)

# Freeze perceptual network (we don't train AlexNet)
perceptual_loss_fn.eval()
for param in perceptual_loss_fn.parameters():
    param.requires_grad = False


# ======================================================================
# T1w
# ======================================================================
def perceptual_inpainting_loss_function_t1w(pred_img, groundtruth, is_training=True):
    """
    Computes Perceptual Loss for 3D inpainting tasks using MONAI's AlexNet-based PerceptualLoss,
    with an additional mask to focus on specific regions.

    Args:
        pred_img (torch.Tensor): Predicted image tensor (B, C, D, H, W)
        groundtruth (torch.Tensor): Ground truth tensor (B, C, D, H, W)
        mask (torch.Tensor): Binary mask tensor (B, C, D, H, W) - 1 for regions to include in loss, 0 to ignore
        is_training (bool): If True, enables gradients. If False (Validation), disables gradients.

    Returns:
        loss (torch.Tensor): Computed perceptual loss
    """
    try:
        # 🔹 Set Perceptual Loss Model Mode
        if is_training:
            perceptual_loss_fn.train()
            for param in perceptual_loss_fn.parameters():
                param.requires_grad = True  # Enable gradients for training
        else:
            perceptual_loss_fn.eval()
            for param in perceptual_loss_fn.parameters():
                param.requires_grad = False  # Freeze parameters during validation

        # 🔹 Ensure tensors are on the correct device
        pred_img = pred_img.to(device)
        groundtruth = groundtruth.to(device)


        # 🔹 Compute Perceptual Loss on Masked Regions
        loss = perceptual_loss_fn(pred_img, groundtruth)

        # 🔹 Ensure gradients are only enabled during training
        if is_training:
            loss.requires_grad_(True)

        return loss

    except Exception as e:
        print(f"❌ Error in perceptual loss function: {e}")
        return torch.tensor(0.0, requires_grad=is_training, device=device)  # Avoid crash during training


# ======================================================================
# T1w+FLAIR
# ======================================================================
def perceptual_inpainting_loss_function_t1w_flair(pred_img, groundtruth):
    """
    Perceptual loss for bimodal inpainting (T1 + FLAIR).

    Args:
        pred_img:    (B, 2, D, H, W) predicted volumes
        groundtruth: (B, 2, D, H, W) ground truth volumes

        channel 0 -> T1
        channel 1 -> FLAIR

    Returns:
        scalar perceptual loss averaged over both modalities.
    """
    try:
        pred_img = pred_img.to(device)
        groundtruth = groundtruth.to(device)

        # Split modalities
        pred_t1   = pred_img[:, 0:1, ...]   # (B,1,D,H,W)
        pred_fl   = pred_img[:, 1:2, ...]
        gt_t1     = groundtruth[:, 0:1, ...]
        gt_fl     = groundtruth[:, 1:2, ...]

        # Compute perceptual loss per modality
        loss_t1 = perceptual_loss_fn(pred_t1, gt_t1)
        loss_fl = perceptual_loss_fn(pred_fl, gt_fl)

        # Average
        loss = 0.5 * (loss_t1 + loss_fl)

        return loss

    except Exception as e:
        print(f"❌ Error in perceptual_inpainting_loss_function: {e}")
        # Avoid crashing training
        return torch.tensor(0.0, requires_grad=True, device=device)


@torch.no_grad()
def compute_bimodal_metrics_t1w_flair(pred_img, groundtruth):
    """
    Compute SSIM & PSNR separately for T1 + FLAIR and also their mean.

    Args:
        pred_img:    (B, 2, D, H, W)
        groundtruth: (B, 2, D, H, W)
    """
    pred_img = pred_img.to(device)
    groundtruth = groundtruth.to(device)

    # Split
    pred_t1 = pred_img[:, 0:1, ...]
    pred_fl = pred_img[:, 1:2, ...]
    gt_t1   = groundtruth[:, 0:1, ...]
    gt_fl   = groundtruth[:, 1:2, ...]

    # ---- SSIM (fix: take mean before .item()) ----
    ssim_t1 = ssim_metric(pred_t1, gt_t1)
    ssim_t1 = ssim_t1.mean().item()     # <--- FIX

    ssim_fl = ssim_metric(pred_fl, gt_fl)
    ssim_fl = ssim_fl.mean().item()     # <--- FIX

    # ---- PSNR (same fix) ----
    psnr_t1 = psnr_metric(pred_t1, gt_t1)
    psnr_t1 = psnr_t1.mean().item()     # <--- FIX

    psnr_fl = psnr_metric(pred_fl, gt_fl)
    psnr_fl = psnr_fl.mean().item()     # <--- FIX

    # ---- Return both per-modality and their averages ----
    return {
        "ssim_t1": ssim_t1,
        "ssim_flair": ssim_fl,
        "ssim_mean": 0.5 * (ssim_t1 + ssim_fl),

        "psnr_t1": psnr_t1,
        "psnr_flair": psnr_fl,
        "psnr_mean": 0.5 * (psnr_t1 + psnr_fl),
    }
