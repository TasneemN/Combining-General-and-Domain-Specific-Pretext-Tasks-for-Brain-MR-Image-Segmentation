import os
import numpy as np
import pandas as pd
import torch
import wandb
import nibabel as nib
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, SSIMMetric
from monai.losses import DiceCELoss
from monai.losses import DiceLoss
from monai.transforms import AsDiscrete
from monai.data import decollate_batch
from monai.utils.enums import MetricReduction


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    # ---- NEW: grad accumulation ----
    effective_batch_size=8,   # desired "virtual" batch size
    max_grad_norm=None,       # e.g., 1.0 to enable clipping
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

    dice_metric = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True)

    # # SSIM on segmentation is non-standard; here computed on one-hot maps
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

    best_val_loss = float("inf")
    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")

    os.makedirs(directory_name, exist_ok=True)
    val_df = pd.read_csv(os.path.join(directory_name, "val_set.csv"))

    # # Optional resume
    # if os.path.exists(checkpoint_path):
    #     ckpt = torch.load(checkpoint_path, map_location=device)
    #     try:
    #         model.load_state_dict(ckpt["state_dict"])
    #         optimizer.load_state_dict(ckpt["optimizer"])
    #         scheduler.load_state_dict(ckpt["scheduler"])
    #         best_val_loss = ckpt.get("best_val_loss", float("inf"))
    #         start_epoch = ckpt.get("epoch", 1) + 1
    #         print(f"Loaded checkpoint. Resuming at epoch {start_epoch} (best val loss={best_val_loss:.6f})", flush=True)
    #     except Exception as e:
    #         print(f"[Resume] failed: {e}", flush=True)

    for epoch in range(start_epoch, max_epochs + 1):
        print(f"\n=== Epoch {epoch}/{max_epochs} ===", flush=True)

        # -------------------------
        # Train (patch-based)
        # -------------------------
        model.train()
        train_loss_sum = 0.0
        dice_metric.reset()
        #train_ssims = []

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

                    # # SSIM on one-hot tensors (avg across classes implicitly)
                    # p_oh = torch.stack(p_proc).float()
                    # y_oh = torch.stack(y_proc).float()
                    # ssim_val = ssim_metric(p_oh, y_oh)
                    # train_ssims.append(float(ssim_val.mean().detach().cpu().item()))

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

        # # SSIM (optional)
        # train_ssim = float(np.mean(train_ssims)) if train_ssims else 0.0

        k = int(train_dice_per_class.numel())
        per_class_str = " | ".join([f"Dice(c{i}): {train_dice_per_class[i].item():.4f}" for i in range(k)])

        print(
            f"Epoch {epoch} - Train Loss: {train_loss:.6f} | "
            f"Dice(mean): {train_dice:.4f} | "
            f"{per_class_str} | "
            #f"SSIM(onehot): {train_ssim:.4f} | "
            f"OptSteps: {opt_steps}",
            flush=True
        )

        # ✅ W&B TRAIN logging (per epoch)
        train_log = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train/loss_epoch": float(train_loss),
            "train/dice_mean": float(train_dice),
          #  "train/ssim_onehot": float(train_ssim),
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
        #val_ssims = []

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

                    # # SSIM on one-hot tensors (avg across classes implicitly)
                    # p_oh = torch.stack(p_proc).float()
                    # y_oh = torch.stack(y_proc).float()
                    # ssim_val = ssim_metric(p_oh, y_oh)
                    # val_ssims.append(float(ssim_val.mean().detach().cpu().item()))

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

        # # SSIM (optional)
        # val_ssim = float(np.mean(val_ssims)) if val_ssims else 0.0

        k = int(val_dice_per_class.numel())
        per_class_str = " | ".join([f"Dice(c{i}): {val_dice_per_class[i].item():.4f}" for i in range(k)])

        print(
            f"Epoch {epoch} - Val Loss: {val_loss:.6f} | "
            f"Dice(mean): {val_dice:.4f} | "
            f"{per_class_str} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}",
            flush=True
        )
        # ✅ W&B VAL logging (per epoch)
        val_log = {
            "epoch": epoch,
            "val/loss_epoch": float(val_loss),
            "val/dice_mean": float(val_dice),
          #  "val/ssim_onehot": float(val_ssim),
        }
        for i in range(int(val_dice_per_class.numel())):
            val_log[f"val/dice_class{i}"] = float(val_dice_per_class[i].detach().cpu().item())
        _wb_log(val_log)

        # Save best by lowest val loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "grad_accum": {
                    "effective_batch_size": int(effective_batch_size),
                    "physical_bs": int(physical_bs),
                    "accum_steps": int(accum_steps),
                },
            }, checkpoint_path)
            print(f"✅ Best model saved at epoch {epoch} (val loss={val_loss:.6f})", flush=True)

        # Always save last
        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "val_loss": float(val_loss),
            "grad_accum": {
                "effective_batch_size": int(effective_batch_size),
                "physical_bs": int(physical_bs),
                "accum_steps": int(accum_steps),
            },
        }, last_model_path)
        print(f"💾 Last model saved at epoch {epoch} -> {last_model_path}", flush=True)

        # Step scheduler (epoch-wise)
        try:
            scheduler.step()
        except Exception as e:
            print(f"[Scheduler] step error: {e}", flush=True)

    print("Training complete.", flush=True)
