import os
import numpy as np
import pandas as pd
import torch
import nibabel as nib
import wandb

from monai.inferers import SlidingWindowInferer
from monai.losses import DiceCELoss
from monai.losses import DiceLoss
from monai.metrics import DiceMetric, SSIMMetric, HausdorffDistanceMetric
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction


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
    DKT_LABEL_VALUES = np.array([
        0,
        1002, 1003, 1005, 1006, 1007, 1008, 1009,
        1010, 1011, 1012, 1013, 1014, 1015, 1016,
        1017, 1018, 1019, 1020, 1021, 1022, 1023,
        1024, 1025, 1026, 1027, 1028, 1029, 1030,
        1031, 1034, 1035,
        2002, 2003, 2005, 2006, 2007, 2008, 2009,
        2010, 2011, 2012, 2013, 2014, 2015, 2016,
        2017, 2018, 2019, 2020, 2021, 2022, 2023,
        2024, 2025, 2026, 2027, 2028, 2029, 2030,
        2031, 2034, 2035,
    ], dtype=np.int16)
    results_dir = os.path.join(directory_name, "test_results")
    os.makedirs(results_dir, exist_ok=True)

    # ---- Load best model (optional) ----
    best_model_path = os.path.join(directory_name, "best_model.pth")

    if os.path.exists(best_model_path):
        ckpt = torch.load(best_model_path, map_location=device)

        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)

        print(
            "✅ Best model loaded for testing.",
            flush=True,
        )

    else:
        print(
            "⚠️ Best model not found. Using current model.",
            flush=True,
        )

    # ---- Load CSV ----
    df = pd.read_csv(test_csv)

    # image path column: 'img' or 'imgs'
    img_col = (
        "img"
        if "img" in df.columns
        else (
            "imgs"
            if "imgs" in df.columns
            else None
        )
    )

    if img_col is None:
        raise ValueError(
            "test_csv must contain an 'img' or 'imgs' column with file paths."
        )

    # seg path column must exist if you want to name GT files consistently
    if "seg" not in df.columns:
        raise ValueError(
            "test_csv must contain a 'seg' column with GT seg file paths."
        )

    df[img_col] = df[img_col].astype(str)
    df["seg"] = df["seg"].astype(str)

    # ---- Sliding-window inferer ----
    # inferer = SlidingWindowInferer(
    #     roi_size=roi_size,
    #     sw_batch_size=sw_batch_size,
    #     overlap=overlap,
    #     mode="gaussian",
    # )
    inferer = SlidingWindowInferer(
        roi_size=roi_size,
        sw_batch_size=1,
        overlap=overlap,
        mode="gaussian",
        sw_device=device,          # model/window calculation on GPU
        device=torch.device("cpu") # full 63-channel output stored on CPU
    )
    # ---- Loss ----
    loss_fn = DiceLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=True,
    )

    # ---- Metrics (per-class outputs) ----
    dice_metric = DiceMetric(
        include_background=False,  # only foreground classes 1-25
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
    )

    hd95_metric = HausdorffDistanceMetric(
        include_background=False,  # only foreground classes 1-25
        reduction=MetricReduction.MEAN_BATCH,
        get_not_nans=True,
        percentile=95,
    )

    # ssim_metric = SSIMMetric(
    #     spatial_dims=3,
    #     data_range=1.0,
    #     win_size=11,
    #     kernel_sigma=1.5,
    #     reduction="mean",
    #     get_not_nans=False,
    # )

    post_pred = None
    post_label = None

    losses = []
#    ssims = []
    case_metric_rows = []

    # IMPORTANT: reset ONCE (not inside the loop)
    dice_metric.reset()
    hd95_metric.reset()

    global_idx = 0  # must match test_loader order; ensure shuffle=False

    # ============================================================
    # TEST LOOP
    # ============================================================

    for bidx, batch in enumerate(test_loader):

        # x = batch["img"].to(device)        # (B, C_in, H, W, D)
        # y = batch["seg"].to(device).long() # (B, 1, H, W, D)

        # logits = inferer(
        #     x,
        #     model,
        # )  # (B, C, H, W, D)
        # testfunction.py
        x = batch["img"].to(device)

        # Keep ground truth on CPU during testing
        y = batch["seg"].long()

        logits = inferer(
            x,
            model,
        )

        if hasattr(logits, "as_tensor"):
            logits = logits.as_tensor()

        # make sure logits are ordinary CPU tensors
        logits = logits.cpu()
        y = y.cpu()

        # init post transforms after we know num_classes
        if post_pred is None or post_label is None:

            num_classes = int(logits.shape[1])

            post_pred = AsDiscrete(
                argmax=True,
                to_onehot=num_classes,
            )

            post_label = AsDiscrete(
                to_onehot=num_classes,
            )

        # --------------------------------------------------------
        # Loss
        # --------------------------------------------------------

        loss_t = loss_fn(
            logits,
            y,
        )

        loss_scalar = float(
            loss_t.detach().cpu().item()
        )

        losses.append(
            loss_scalar
        )

        # --------------------------------------------------------
        # Metrics update
        # --------------------------------------------------------

        y_list = decollate_batch(y)
        p_list = decollate_batch(logits)

        y_proc = [
            post_label(yy)
            for yy in y_list
        ]

        p_proc = [
            post_pred(pp)
            for pp in p_list
        ]

        dice_metric(
            y_pred=p_proc,
            y=y_proc,
        )

        hd95_metric(
            y_pred=p_proc,
            y=y_proc,
        )

        # --------------------------------------------------------
        # SSIM
        # --------------------------------------------------------

        # p_oh = torch.stack(
        #     p_proc
        # ).float()

        # y_oh = torch.stack(
        #     y_proc
        # ).float()

        # ssim_val = ssim_metric(
        #     p_oh,
        #     y_oh,
        # )

        # ssims.append(
        #     float(
        #         ssim_val.mean()
        #         .detach()
        #         .cpu()
        #         .item()
        #     )
        # )

        # ========================================================
        # Save ALL results for each item in batch
        # ========================================================

        B = x.shape[0]

        for i in range(B):

            if global_idx >= len(df):
                break

            img_path = df.iloc[
                global_idx
            ][img_col]

            seg_path = df.iloc[
                global_idx
            ]["seg"]

            # ----------------------------------------------------
            # Base image name
            # ----------------------------------------------------

            base_img = os.path.basename(
                str(img_path)
            )

            if base_img.endswith(".nii.gz"):
                base_img = base_img[:-7]

            elif base_img.endswith(".nii"):
                base_img = base_img[:-4]

            else:
                base_img = os.path.splitext(
                    base_img
                )[0]

            # ----------------------------------------------------
            # Base segmentation name
            # ----------------------------------------------------

            base_seg = os.path.basename(
                str(seg_path)
            )

            if base_seg.endswith(".nii.gz"):
                base_seg = base_seg[:-7]

            elif base_seg.endswith(".nii"):
                base_seg = base_seg[:-4]

            else:
                base_seg = os.path.splitext(
                    base_seg
                )[0]

            # ----------------------------------------------------
            # Affine/header from original image
            # ----------------------------------------------------

            orig_nii = nib.load(
                img_path
            )

            affine = orig_nii.affine
            header = orig_nii.header

            # ----------------------------------------------------
            # Save input image tensor
            # ----------------------------------------------------

            img_np = (
                x[i, 0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            # ----------------------------------------------------
            # Ground truth + prediction label maps
            # ----------------------------------------------------
            gt_class = (
                y[i]
                .detach()
                .cpu()
                .numpy()
                .squeeze()
                .astype(np.int64)
            )

            pred_class = (
                torch.argmax(
                    logits[i],
                    dim=0,
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            # ----------------------------------------------------
            # Convert 0..62 back to original DKT label IDs
            # ----------------------------------------------------

            gt_lbl = DKT_LABEL_VALUES[gt_class]

            pred_lbl = DKT_LABEL_VALUES[pred_class]


            # ====================================================
            # Per-image metrics
            # ====================================================

            # Keep batch dimension
            item_logits = logits[
                i:i + 1
            ]

            item_label = y[
                i:i + 1
            ]

            # ----------------------------------------------------
            # Dice loss for this individual image
            # ----------------------------------------------------

            item_loss_t = loss_fn(
                item_logits,
                item_label,
            )

            item_loss = float(
                item_loss_t
                .detach()
                .cpu()
                .item()
            )

            # ----------------------------------------------------
            # Processed one-hot prediction and label
            # ----------------------------------------------------

            item_pred_onehot = (
                p_proc[i]
                .unsqueeze(0)
                .float()
            )

            item_label_onehot = (
                y_proc[i]
                .unsqueeze(0)
                .float()
            )

            # ----------------------------------------------------
            # Per-image Dice
            # ----------------------------------------------------

            item_dice_metric = DiceMetric(
                include_background=False,
                reduction=MetricReduction.MEAN_BATCH,
                get_not_nans=True,
            )

            item_dice_metric(
                y_pred=item_pred_onehot,
                y=item_label_onehot,
            )

            item_dice_out = (
                item_dice_metric.aggregate()
            )

            item_dice_values = (
                item_dice_out[0]
                if isinstance(
                    item_dice_out,
                    tuple,
                )
                else item_dice_out
            )

            item_dice_values = (
                item_dice_values
                .detach()
                .cpu()
                .reshape(-1)
            )

            item_dice_metric.reset()

            # ----------------------------------------------------
            # Overall Dice for this image
            # Mean over foreground classes 1-25
            # ----------------------------------------------------

            item_overall_dice = float(
                torch.nanmean(
                    item_dice_values
                ).item()
            )

            # ----------------------------------------------------
            # Per-image HD95
            # ----------------------------------------------------

            item_hd95_metric = HausdorffDistanceMetric(
                include_background=False,
                reduction=MetricReduction.MEAN_BATCH,
                get_not_nans=True,
                percentile=95,
            )

            # Initialize all foreground HD95 values as NaN.
            # If HD95 succeeds, these are replaced below.
            item_hd95_values = torch.full(
                (
                    item_dice_values.numel(),
                ),
                float("nan"),
            )

            try:

                item_hd95_metric(
                    y_pred=item_pred_onehot,
                    y=item_label_onehot,
                )

                item_hd95_out = (
                    item_hd95_metric.aggregate()
                )

                item_hd95_values = (
                    item_hd95_out[0]
                    if isinstance(
                        item_hd95_out,
                        tuple,
                    )
                    else item_hd95_out
                )

                item_hd95_values = (
                    item_hd95_values
                    .detach()
                    .cpu()
                    .reshape(-1)
                )

            except Exception as error:

                print(
                    f"[HD95 warning] "
                    f"{base_img}: {error}",
                    flush=True,
                )

            finally:

                item_hd95_metric.reset()

            # ====================================================
            # Save one metrics row for this test image
            # ====================================================

            row = {
                "image_name": os.path.basename(
                    str(img_path)
                ),
                "Dice Loss": item_loss,
                "Overall Dice": item_overall_dice,
            }

            # Dice for foreground classes 1-25
            for c in range(
                item_dice_values.numel()
            ):

                row[
                    f"Dice(class_{c+1})"
                ] = float(
                    item_dice_values[c]
                    .item()
                )

            # HD95 for foreground classes 1-25
            for c in range(
                item_hd95_values.numel()
            ):

                row[
                    f"HD95(class_{c+1})"
                ] = float(
                    item_hd95_values[c]
                    .item()
                )

            case_metric_rows.append(
                row
            )

            # ====================================================
            # Save NIfTI outputs
            # ====================================================

            save_img_path = os.path.join(
                results_dir,
                f"{base_img}_img.nii.gz",
            )

            save_gt_path = os.path.join(
                results_dir,
                f"{base_seg}_gt.nii.gz",
            )

            save_pred_path = os.path.join(
                results_dir,
                f"{base_img}_pred.nii.gz",
            )

            nib.save(
                nib.Nifti1Image(
                    img_np,
                    affine,
                    header=header,
                ),
                save_img_path,
            )

            nib.save(
                nib.Nifti1Image(
                    gt_lbl,
                    affine,
                    header=header,
                ),
                save_gt_path,
            )

            nib.save(
                nib.Nifti1Image(
                    pred_lbl,
                    affine,
                    header=header,
                ),
                save_pred_path,
            )

            # ====================================================
            # Print all 25 Dice values for this image
            # ====================================================

            item_dice_str = " | ".join(
                [
                    (
                        f"Dice(class_{c+1})="
                        f"{float(item_dice_values[c]):.4f}"
                    )
                    for c in range(
                        item_dice_values.numel()
                    )
                ]
            )

            print(
                f"[Test image {global_idx + 1}] "
                f"{os.path.basename(str(img_path))} | "
                f"Overall Dice={item_overall_dice:.4f} | "
                f"{item_dice_str} | "
                f"Dice Loss={item_loss:.4f}",
                flush=True,
            )

            global_idx += 1

        if bidx < 5:
            print(
                f"[Test] Batch {bidx}: "
                f"Loss={loss_scalar:.4f}",
                flush=True,
            )

    # ============================================================
    # Aggregate metrics
    # ============================================================

    avg_loss = (
        float(np.mean(losses))
        if losses
        else 0.0
    )

        # avg_ssim = (
        #     float(np.mean(ssims))
        #     if ssims
        #     else 0.0
        # )

    # ------------------------------------------------------------
    # Dice
    # ------------------------------------------------------------

    dice_out = (
        dice_metric.aggregate()
    )

    dice_per_class = (
        dice_out[0]
        if isinstance(
            dice_out,
            tuple,
        )
        else dice_out
    )

    dice_per_class = (
        dice_per_class
        .detach()
        .cpu()
    )

    if dice_per_class.ndim == 2:
        dice_per_class = (
            dice_per_class.mean(0)
        )

    # ------------------------------------------------------------
    # HD95
    # ------------------------------------------------------------

    hd_out = (
        hd95_metric.aggregate()
    )

    hd_per_class = (
        hd_out[0]
        if isinstance(
            hd_out,
            tuple,
        )
        else hd_out
    )

    hd_per_class = (
        hd_per_class
        .detach()
        .cpu()
    )

    if hd_per_class.ndim == 2:
        hd_per_class = (
            hd_per_class.mean(0)
        )

    C = int(
        dice_per_class.numel()
    )

    # ------------------------------------------------------------
    # Mean foreground Dice
    # ------------------------------------------------------------

    avg_dice = (
        float(
            torch.nanmean(
                dice_per_class
            ).item()
        )
        if C > 0
        else 0.0
    )

    # ------------------------------------------------------------
    # Mean foreground HD95
    # ------------------------------------------------------------

    avg_hd95 = (
        float(
            torch.nanmean(
                hd_per_class
            ).item()
        )
        if hd_per_class.numel() > 0
        else 0.0
    )

    # ------------------------------------------------------------
    # Foreground classes are classes 1-25
    # ------------------------------------------------------------

    dice_str = " | ".join(
        [
            (
                f"Dice(class_{i+1})="
                f"{float(dice_per_class[i]):.4f}"
            )
            for i in range(C)
        ]
    )

    hd_str = " | ".join(
        [
            (
                f"HD95(class_{i+1})="
                f"{float(hd_per_class[i]):.4f}"
            )
            for i in range(
                hd_per_class.numel()
            )
        ]
    )

    print(
        f"Average Test Dice Loss: {avg_loss:.6f}, "
        f"Average Dice(mean): {avg_dice:.4f}, "
        f"{dice_str}, "
        f"Average HD95(mean): {avg_hd95:.4f}, "
        f"{hd_str}",
        flush=True
    )

    # ============================================================
    # Save per-image metrics table
    # ============================================================

    case_metrics_df = pd.DataFrame(
        case_metric_rows
    )

    case_metrics_csv = os.path.join(
        results_dir,
        "test_case_metrics.csv",
    )

    case_metrics_df.to_csv(
        case_metrics_csv,
        index=False,
    )

    # ============================================================
    # Save overall test metrics table
    # ============================================================

    overall_row = {
        "Overall Dice Loss": avg_loss,
        "Overall Dice": avg_dice,
        "Overall HD95": avg_hd95,
        "Number of Test Images": global_idx,
    }

    # Overall Dice for each foreground class
    for c in range(C):

        overall_row[
            f"Dice(class_{c+1})"
        ] = float(
            dice_per_class[c]
            .item()
        )

    # Overall HD95 for each foreground class
    for c in range(
        hd_per_class.numel()
    ):

        overall_row[
            f"HD95(class_{c+1})"
        ] = float(
            hd_per_class[c]
            .item()
        )

    overall_metrics_df = pd.DataFrame(
        [overall_row]
    )

    overall_metrics_csv = os.path.join(
        results_dir,
        "test_overall_metrics.csv",
    )

    overall_metrics_df.to_csv(
        overall_metrics_csv,
        index=False,
    )

    print(
        f"✅ Per-image metrics saved to: "
        f"{case_metrics_csv}",
        flush=True,
    )

    print(
        f"✅ Overall metrics saved to: "
        f"{overall_metrics_csv}",
        flush=True,
    )

    # ============================================================
    # W&B
    # ============================================================

    if getattr(
        wandb,
        "run",
        None,
    ) is not None:

        case_metrics_table = wandb.Table(
            dataframe=case_metrics_df
        )

        overall_metrics_table = wandb.Table(
            dataframe=overall_metrics_df
        )

        _wb_log({
            # W&B tables
            "test/case_metrics_table":
                case_metrics_table,

            "test/overall_metrics_table":
                overall_metrics_table,

            # Main overall metrics
            "test/overall_dice_loss":
                avg_loss,

            "test/overall_dice":
                avg_dice,

            "test/overall_hd95":
                avg_hd95,

            # Other existing metrics
            # "test/avg_ssim_onehot":
            #     avg_ssim,

            "test/num_samples":
                int(global_idx),

            "test/num_batches":
                int(len(losses)),

            # Dice for foreground classes 1-25
            **{
                f"test/dice_class{i+1}":
                    float(
                        dice_per_class[i]
                        .item()
                    )
                for i in range(C)
            },

            # HD95 for foreground classes 1-25
            **{
                f"test/hd95_class{i+1}":
                    float(
                        hd_per_class[i]
                        .item()
                    )
                for i in range(
                    int(
                        hd_per_class.numel()
                    )
                )
            },
        })

        # --------------------------------------------------------
        # W&B summary
        # --------------------------------------------------------

        wandb.run.summary[
            "test_overall_dice_loss"
        ] = avg_loss

        wandb.run.summary[
            "test_overall_dice"
        ] = avg_dice

        wandb.run.summary[
            "test_overall_hd95"
        ] = avg_hd95

        wandb.run.summary[
            "test_num_samples"
        ] = int(global_idx)

        # Save Dice class 1-25 in summary
        for i in range(C):

            wandb.run.summary[
                f"test_dice_class{i+1}"
            ] = float(
                dice_per_class[i]
                .item()
            )

        # Save HD95 class 1-25 in summary
        for i in range(
            hd_per_class.numel()
        ):

            wandb.run.summary[
                f"test_hd95_class{i+1}"
            ] = float(
                hd_per_class[i]
                .item()
            )

    print(
        f"✅ Saved {global_idx} test cases into: "
        f"{results_dir}",
        flush=True,
    )

    print(
        "Testing complete.",
        flush=True,
    )