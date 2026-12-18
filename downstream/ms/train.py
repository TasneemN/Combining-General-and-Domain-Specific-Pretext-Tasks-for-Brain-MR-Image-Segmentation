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

##################Train function#####################

def apply_training_strategy(model, strategy: str):
    """
    strategy:
      - "decoder_head": freeze encoder, train decoder + head
      - "head":         freeze everything, train head only
      - "all":          train all layers
    """
    s = (strategy or "").lower().strip()

    if s in ("decoder_head", "decoder+head", "decoder", "decoder_head_only"):
        freeze_encoder_train_decoder_only(model)

    elif s in ("head", "head_only"):
        freeze_all_train_head_only(model)

    elif s in ("all", "full", "full_finetune", "unfreeze_all"):
        unfreeze_all_train_all(model)

    else:
        raise ValueError(
            f"Unknown training strategy '{strategy}'. Use one of: 'decoder_head', 'head', 'all'."
        )


def apply_strategy_schedule(epoch: int, model, optimizer, schedule):
    """
    If schedule has an entry for this epoch, apply it:
      - freeze/unfreeze strategy
      - rebuild optimizer so it only includes trainable params
      - optionally set lr

    schedule example:
      [{"epoch": 1, "strategy": "head", "lr": 1e-3}, ...]
    """
    if not schedule:
        return optimizer, False, None

    # get all events that match this epoch (if multiple, last one wins)
    events = [it for it in schedule if int(it.get("epoch", -1)) == int(epoch)]
    if not events:
        return optimizer, False, None

    event = events[-1]
    strategy = event.get("strategy", None)
    lr = event.get("lr", None)

    apply_training_strategy(model, strategy)

    # IMPORTANT: optimizer must be rebuilt after changing requires_grad
    #optimizer = rebuild_optimizer_same_hparams(optimizer, model)

    # optional lr update
    if lr is not None:
        set_lr(optimizer, float(lr))

    print(f"[Schedule] Epoch {epoch}: strategy='{strategy}', lr={lr}", flush=True)
    return optimizer, True, event
def _finite(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item() if isinstance(x, torch.Tensor) else True


def _wb_log(data: dict):
    if getattr(wandb, "run", None) is not None:
        try:
            wandb.log(data)
        except Exception as e:
            print(f"[wandb] log skipped: {e}", flush=True)
def freeze_encoder_train_decoder_only(model):
    m = model.module if hasattr(model, "module") else model

    # ---- freeze encoder/backbone + bottleneck ----
    for p in m.swinViT.parameters():   p.requires_grad = False
    for p in m.encoder1.parameters(): p.requires_grad = False
    for p in m.encoder2.parameters(): p.requires_grad = False
    for p in m.encoder3.parameters(): p.requires_grad = False
    for p in m.encoder4.parameters(): p.requires_grad = False
    for p in m.encoder10.parameters(): p.requires_grad = False

    # ---- unfreeze decoder + out head ----
    for p in m.decoder5.parameters(): p.requires_grad = True
    for p in m.decoder4.parameters(): p.requires_grad = True
    for p in m.decoder3.parameters(): p.requires_grad = True
    for p in m.decoder2.parameters(): p.requires_grad = True
    for p in m.decoder1.parameters(): p.requires_grad = True
    for p in m.out.parameters():      p.requires_grad = True

    # sanity print
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in m.parameters())
    print(f"[Freeze] Trainable params: {n_train}/{n_total} ({100*n_train/n_total:.2f}%)", flush=True)

def freeze_all_train_head_only(model):
    m = model.module if hasattr(model, "module") else model

    # ---- freeze EVERYTHING ----
    for p in m.parameters():
        p.requires_grad = False

    # ---- unfreeze ONLY the head ----
    for p in m.out.parameters():
        p.requires_grad = True

    # sanity check
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in m.parameters())
    print(
        f"[Freeze] Trainable params (HEAD ONLY): "
        f"{n_train}/{n_total} ({100*n_train/n_total:.4f}%)",
        flush=True,
    )
def unfreeze_all_train_all(model):
    m = model.module if hasattr(model, "module") else model

    # ---- unfreeze EVERYTHING ----
    for p in m.parameters():
        p.requires_grad = True

    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in m.parameters())
    print(
        f"[Freeze] Trainable params (ALL): "
        f"{n_train}/{n_total} ({100*n_train/n_total:.4f}%)",
        flush=True,
    )
def rebuild_optimizer_same_hparams(optimizer, model):
    opt_class = type(optimizer)
    defaults = optimizer.defaults.copy()  # keeps lr, betas, weight_decay, etc.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return opt_class(trainable_params, **defaults)

def set_lr(optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr

def _peek_batch(name, loader):
    try:
        b = next(iter(loader))
    except StopIteration:
        print(f"[{name}] loader is EMPTY!")
        return

    info = {}
    for k, v in b.items():
        if torch.is_tensor(v):
            info[k] = {"dtype": str(v.dtype), "shape": tuple(v.shape), "device": str(v.device)}
        else:
            info[k] = {"type": type(v).__name__}
    print(f"[{name}] sample batch summary:", info, flush=True)

    # Required keys for segmentation
    for k in ("img", "seg"):
        if k not in b:
            raise RuntimeError(f"[{name}] missing key '{k}' in batch dict")
        if not torch.is_tensor(b[k]):
            raise RuntimeError(f"[{name}] '{k}' is {type(b[k]).__name__}, expected torch.Tensor.")
        if b[k].ndim != 5:
            raise RuntimeError(f"[{name}] '{k}' has shape {tuple(b[k].shape)}, expected 5D tensor.")


def train(
    train_loader,
    train_csv,
    val_loader,
    model,
    optimizer,
    scheduler,
    max_epochs,
    directory_name,
    start_epoch=1,
    roi_size=(128, 128, 128),
    sw_batch_size=1,
    overlap=0.5,
    best_dice_score = -1.0,
    # ---- NEW: grad accumulation ----march1st
    effective_batch_size=8,   # desired "virtual" batch size
    max_grad_norm=None,       # e.g., 1.0 to enable clipping
    
    training_strategy=None,      # NEW: fixed strategy
    strategy_schedule=None,      # NEW: list of phases
):
    model.to(device)

    # One-time sanity checks
    _peek_batch("TRAIN", train_loader)
    _peek_batch("VAL", val_loader)

    # ---- NEW: compute accumulation steps ----
    try:
        first_b = next(iter(train_loader))
        physical_bs = int(first_b["img"].shape[0])
    except Exception:
        physical_bs = 1

    accum_steps = max(1, effective_batch_size // max(1, physical_bs))

    if effective_batch_size % max(1, physical_bs) != 0:
        print(
            f"[GradAccum] Warning: effective_batch_size={effective_batch_size} is not divisible by physical_bs={physical_bs}. "
            f"Using accum_steps={accum_steps} -> effective ~ {accum_steps * physical_bs}.",
            flush=True
        )

    print(
        f"[GradAccum] physical_bs={physical_bs}, accum_steps={accum_steps}, effective_bs≈{accum_steps * physical_bs}",
        flush=True
    )

    # ----- Loss -----
    loss_fn = DiceLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=True,
    )

    dice_metric = DiceMetric(include_background=False, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True)

    # SSIM on segmentation is non-standard; here computed on one-hot maps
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

    #best_val_loss = float("inf")
    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")

    os.makedirs(directory_name, exist_ok=True)
    val_df = pd.read_csv(os.path.join(directory_name, "val_set.csv"))


    # Track curves for plotting  <-- NEW
    epochs_list = []
    train_losses = []
    val_losses = []
    mean_dice_scores = []
    per_class_dice_scores = []   # list of lists: [ [c0,c1,...], [c0,c1,...], ... ]

    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")
    
    epochs_list = []
    for epoch in range(start_epoch, max_epochs + 1):
        print(f"\n=== Epoch {epoch}/{max_epochs} ===", flush=True)
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.8f}", flush=True)

                # ---- Strategy switching (flexible) ----
        optimizer, did_switch, _ = apply_strategy_schedule(epoch, model, optimizer, strategy_schedule)

        # If no schedule was provided, allow a single fixed strategy applied once at start
        if (not strategy_schedule) and (training_strategy is not None) and (epoch == start_epoch):
            apply_training_strategy(model, training_strategy)
            #optimizer = rebuild_optimizer_same_hparams(optimizer, model)
            print(f"[Strategy] Using fixed training_strategy='{training_strategy}'", flush=True)
        # -------------------------
        # PHASE SWITCHING (TOP OF EPOCH)
        # -------------------------
        # if epoch == 1:
        #     freeze_all_train_head_only(model)
        #     optimizer = rebuild_optimizer_same_hparams(optimizer, model)
        #     set_lr(optimizer, 1e-3)

        # elif epoch == 51:
        #     freeze_encoder_train_decoder_only(model)
        #     optimizer = rebuild_optimizer_same_hparams(optimizer, model)
        #     set_lr(optimizer, 1e-4)

        # elif epoch == 251:
        #     unfreeze_all_train_all(model)
        #     optimizer = rebuild_optimizer_same_hparams(optimizer, model)
        #     set_lr(optimizer, 5e-5)
        # if epoch == 1:
        #     freeze_encoder_train_decoder_only(model)
        #     optimizer = rebuild_optimizer_same_hparams(optimizer, model)
        #     set_lr(optimizer, 1e-3)

        # elif epoch == 151:
        #     unfreeze_all_train_all(model)
        #     optimizer = rebuild_optimizer_same_hparams(optimizer, model)
        #     set_lr(optimizer, 1e-4)


        # Clear grads once at start of epoch
        optimizer.zero_grad(set_to_none=True)

        # -------------------------
        # Train (patch-based)
        # -------------------------

        model.train()
        train_loss_sum = 0.0
        dice_metric.reset()
        train_ssims = []

        # ---- NEW: init grad accumulation ----
        optimizer.zero_grad(set_to_none=True)
        opt_steps = 0  # number of optimizer.step() calls this epoch

        for batch_idx, batch in enumerate(train_loader):
            try:
                x = batch["img"].to(device)            # (B, 2, ...)
                y = batch["seg"].to(device).long()     # (B, 1, ...), integer labels

                logits = model(x)                      # (B, C, ...)

                # Initialize post transforms after we know C
                if post_pred is None or post_label is None:
                    num_classes = int(logits.shape[1])
                    post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
                    post_label = AsDiscrete(to_onehot=num_classes)

                loss = loss_fn(logits, y)
                if not _finite(loss):
                    print(f"[Train] Non-finite loss at batch {batch_idx}", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                # ---- NEW: scale loss for accumulation ----
                loss_scaled = loss / accum_steps
                loss_scaled.backward()

                # Track *unscaled* loss for epoch average
                train_loss_sum += float(loss.item())

                # ---- NEW: step only every accum_steps (or last batch) ----
                do_step = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == len(train_loader))
                if do_step:
                    if max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_steps += 1

                # Metrics (optional during train)
                with torch.no_grad():
                    y_list = decollate_batch(y)
                    p_list = decollate_batch(logits)

                    y_proc = [post_label(yy) for yy in y_list]
                    p_proc = [post_pred(pp) for pp in p_list]

                    dice_metric(y_pred=p_proc, y=y_proc)

                    # SSIM on one-hot tensors (avg across classes implicitly)
                    p_oh = torch.stack(p_proc).float()
                    y_oh = torch.stack(y_proc).float()
                    ssim_val = ssim_metric(p_oh, y_oh)
                    train_ssims.append(float(ssim_val.mean().detach().cpu().item()))

            except Exception as e:
                print(f"[Train] batch {batch_idx} error: {e}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Clear partial grads on failure
                optimizer.zero_grad(set_to_none=True)
                continue

        train_loss = train_loss_sum / max(1, len(train_loader))
        train_dice_t = dice_metric.aggregate()
        if isinstance(train_dice_t, tuple):
            train_dice_t, _ = train_dice_t  # drop not_nans

        train_dice = float(train_dice_t.mean().detach().cpu().item()) if len(train_loader) > 0 else 0.0

        # per-class dice
        train_dice_per_class = (
            train_dice_t.view(-1, train_dice_t.shape[-1]).mean(0)
            if train_dice_t.ndim > 1 else train_dice_t
        )

        train_ssim = float(np.mean(train_ssims)) if train_ssims else 0.0

        k = int(train_dice_per_class.numel())
        per_class_str = " | ".join([f"Dice(c{i}): {train_dice_per_class[i].item():.4f}" for i in range(k)])

        print(
            f"Epoch {epoch} - Train Loss: {train_loss:.6f} | "
            f"Dice(mean): {train_dice:.4f} | "
            f"{per_class_str} | "
            f"SSIM(onehot): {train_ssim:.4f} | "
            f"OptSteps: {opt_steps}",
            flush=True
        )

        # ✅ W&B TRAIN logging (per epoch)
        train_log = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train/loss_epoch": float(train_loss),
            "train/dice_mean": float(train_dice),
            "train/ssim_onehot": float(train_ssim),
            "train/effective_batch_size": int(effective_batch_size),
            "train/physical_batch_size": int(physical_bs),
            "train/accum_steps": int(accum_steps),
            "train/optimizer_steps_epoch": int(opt_steps),
        }
        for i in range(int(train_dice_per_class.numel())):
            train_log[f"train/dice_class{i}"] = float(train_dice_per_class[i].detach().cpu().item())
        _wb_log(train_log)

        # -------------------------
        # Validation (whole volume)
        # sliding window inference
        # -------------------------
        model.eval()
        val_loss_sum = 0.0
        dice_metric.reset()
        val_ssims = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                try:
                    x = batch["img"].to(device)        # full volume
                    y = batch["seg"].to(device).long()

                    logits = sliding_window_inference(
                        inputs=x,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=model,
                        overlap=overlap,
                    )

                    if batch_idx % 10 == 0:
                        try:
                            img_path = val_df.iloc[batch_idx]["img"]
                            seg_path = val_df.iloc[batch_idx]["seg"]

                            base_img = os.path.basename(img_path).replace(".nii.gz", "")
                            base_seg = os.path.basename(seg_path).replace(".nii.gz", "")

                            save_dir = os.path.join(directory_name, "val_debug")
                            os.makedirs(save_dir, exist_ok=True)

                            img_np = x[0].detach().cpu().numpy().squeeze().astype(np.float32)
                            gt_np  = y[0].detach().cpu().numpy().squeeze().astype(np.float32)
                            pred_np = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.float32)

                            affine = nib.load(img_path).affine

                            nib.save(
                                nib.Nifti1Image(img_np, affine),
                                os.path.join(save_dir, f"{base_img}_b{batch_idx}_img.nii.gz"),
                            )
                            nib.save(
                                nib.Nifti1Image(gt_np, affine),
                                os.path.join(save_dir, f"{base_seg}_b{batch_idx}_gt.nii.gz"),
                            )
                            nib.save(
                                nib.Nifti1Image(pred_np, affine),
                                os.path.join(save_dir, f"{base_img}_b{batch_idx}_pred.nii.gz"),
                            )

                            print(f"[VAL DEBUG] Saved batch {batch_idx}", flush=True)

                        except Exception as e:
                            print(f"[VAL DEBUG] Save failed at batch {batch_idx}: {e}", flush=True)

                    # Initialize post transforms after we know C (if not already)
                    if post_pred is None or post_label is None:
                        num_classes = int(logits.shape[1])
                        post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
                        post_label = AsDiscrete(to_onehot=num_classes)

                    val_loss_t = loss_fn(logits, y)
                    if _finite(val_loss_t):
                        val_loss_sum += float(val_loss_t.item())

                    y_list = decollate_batch(y)
                    p_list = decollate_batch(logits)

                    y_proc = [post_label(yy) for yy in y_list]
                    p_proc = [post_pred(pp) for pp in p_list]

                    dice_metric(y_pred=p_proc, y=y_proc)

                    p_oh = torch.stack(p_proc).float()
                    y_oh = torch.stack(y_proc).float()
                    ssim_val = ssim_metric(p_oh, y_oh)
                    val_ssims.append(float(ssim_val.mean().detach().cpu().item()))

                except Exception as e:
                    print(f"[Val] batch {batch_idx} error: {e}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

        val_loss = val_loss_sum / max(1, len(val_loader))

        val_dice_out = dice_metric.aggregate()
        val_dice_t = val_dice_out[0] if isinstance(val_dice_out, tuple) else val_dice_out

        val_dice = float(val_dice_t.mean().detach().cpu().item()) if len(val_loader) > 0 else 0.0

        val_dice_per_class = (
            val_dice_t.view(-1, val_dice_t.shape[-1]).mean(0)
            if val_dice_t.ndim > 1 else val_dice_t
        )

        val_ssim = float(np.mean(val_ssims)) if val_ssims else 0.0

        k = int(val_dice_per_class.numel())
        per_class_str = " | ".join([f"Dice(c{i}): {val_dice_per_class[i].item():.4f}" for i in range(k)])

        print(
            f"Epoch {epoch} - Val Loss: {val_loss:.6f} | "
            f"Dice(mean): {val_dice:.4f} | "
            f"{per_class_str} | "
            f"SSIM(onehot): {val_ssim:.4f}",
            flush=True
        )
        # -------------------------
        # Track for plotting  <-- NEW
        # -------------------------
        epochs_list.append(epoch)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        mean_dice_scores.append(val_dice)

        # store per-class dice as a python list
        per_class_dice_scores.append([float(val_dice_per_class[i].item()) for i in range(int(val_dice_per_class.numel()))])

        # -------------------------
        # Plot and save loss curves <-- NEW
        # -------------------------
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_list, train_losses, 'b-', label='Train Loss', linewidth=2)
        plt.plot(epochs_list, val_losses, 'r-', label='Val Loss', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training and Validation Loss', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(directory_name, "loss_curves.png"), dpi=150, bbox_inches='tight')
        plt.close()

        # -------------------------
        # Plot and save Dice curves <-- NEW
        # -------------------------
        plt.figure(figsize=(10, 6))
        plt.plot(epochs_list, mean_dice_scores, 'g-', label='Mean Dice', linewidth=2)

        # plot each class dice
        num_classes = len(per_class_dice_scores[0])
        for ci in range(num_classes):
            cls_curve = [row[ci] for row in per_class_dice_scores]
            plt.plot(epochs_list, cls_curve, linewidth=2, label=f"Class {ci} Dice")

        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Dice Score', fontsize=12)
        plt.title('Validation Dice Scores', fontsize=14)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        plt.tight_layout()
        plt.savefig(os.path.join(directory_name, "dice_curves.png"), dpi=150, bbox_inches='tight')
        plt.close()
        # ✅ W&B VAL logging (per epoch)
        val_log = {
            "epoch": epoch,
            "val/loss_epoch": float(val_loss),
            "val/dice_mean": float(val_dice),
            "val/ssim_onehot": float(val_ssim),
        }
        for i in range(int(val_dice_per_class.numel())):
            val_log[f"val/dice_class{i}"] = float(val_dice_per_class[i].detach().cpu().item())
        _wb_log(val_log)

        # Save best by HIGHEST mean validation Dice  <-- CHANGED
        if val_dice > best_dice_score:
            best_dice_score = val_dice
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_loss": float(val_loss),
                "val_dice": float(val_dice),
                "best_dice_score": float(best_dice_score),
                "grad_accum": {
                    "effective_batch_size": int(effective_batch_size),
                    "physical_bs": int(physical_bs),
                    "accum_steps": int(accum_steps),
                },
                # optional: save curves inside best checkpoint too
                "train_losses": train_losses,
                "val_losses": val_losses,
                "mean_dice_scores": mean_dice_scores,
                "epochs_list": epochs_list,
            }, checkpoint_path)
            print(f"✅ Best model saved at epoch {epoch} (best mean dice={best_dice_score:.4f})", flush=True)
        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_dice_score": float(best_dice_score),
            "val_loss": float(val_loss),
            "val_dice": float(val_dice),
            "grad_accum": {
                "effective_batch_size": int(effective_batch_size),
                "physical_bs": int(physical_bs),
                "accum_steps": int(accum_steps),
            },
            "train_losses": train_losses,
            "val_losses": val_losses,
            "mean_dice_scores": mean_dice_scores,
            "per_class_dice_scores": per_class_dice_scores,
            "epochs_list": epochs_list,
        }, last_model_path)
        print(f"💾 Last model saved at epoch {epoch} -> {last_model_path}", flush=True)

        # Step scheduler (epoch-wise)
        try:
            scheduler.step()
        except Exception as e:
            print(f"[Scheduler] step error: {e}", flush=True)

    print("Training complete.", flush=True)
