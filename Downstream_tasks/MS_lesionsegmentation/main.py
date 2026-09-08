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
# -----------------------------
#######transforms#############
# -----------------------------


# Train
train_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),

    # Scale only image modalities
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),

    # Random patches for training
    RandSpatialCropd(
        keys=["img", "t2f", "seg"],
        roi_size=(128, 128, 128)
    ),

    # Multi-modal input
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),

    # Label safety
    CastToTyped(keys=["seg"], dtype="int64"),
    

    EnsureTyped(keys=["img", "seg"], track_meta=True),
])

# Validation

val_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),
    CastToTyped(keys=["seg"], dtype="int64"),
    EnsureTyped(keys=["img", "seg"], track_meta=True),
])

# Test (no crop; use sliding window inference)
test_transforms = Compose([
    LoadImaged(keys=["img", "t2f", "seg"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "t2f"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["img", "t2f"], name="img", dim=0),
    DeleteItemsd(keys=["t2f"]),
    CastToTyped(keys=["seg"], dtype="int64"),
    EnsureTyped(keys=["img", "seg"], track_meta=True),
])
# -----------------------------
#########loading data#########
# -----------------------------
def load_data(
    directory_name,
    full_data_path,
    test_samples_per_group=15,
    val_samples_per_group=20,
    train_samples_total=None,
    train_transforms=train_transforms,
    val_transforms=val_transforms,
    test_transforms=test_transforms,
    cache_rate=1.0,
    num_workers=0,
    batch_size=2,
    seed=42,
):
    import os, numpy as np, pandas as pd, torch

    from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped
    from monai.data import CacheDataset, ThreadDataLoader, list_data_collate as monai_list_data_collate

    df = pd.read_csv(full_data_path)

    # require all three columns (you checked existence of all 3 files already)
    required = {"img", "seg", "t2f"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {missing} in CSV {full_data_path}")

    df = df.drop_duplicates().dropna(subset=["img", "seg", "t2f"]).reset_index(drop=True)
    for c in ["img", "seg", "t2f"]:
        df[c] = df[c].astype(str).str.strip()
    # Patient grouping: P10_T1_T1.nii.gz, P10_T2_T1.nii.gz, P10_T3_T1.nii.gz -> patient_id = "P10"
    df["patient_id"] = df["img"].apply(lambda p: os.path.basename(p).split("_")[0])



    def _exists(p: str) -> bool:
        try: return isinstance(p, str) and os.path.exists(p)
        except Exception: return False

    exist_mask = df["img"].apply(_exists) & df["seg"].apply(_exists) & df["t2f"].apply(_exists)

    df = df[exist_mask].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No valid rows with existing img/seg/t2f paths.")


    # shuffle & split
    # shuffle & split (PATIENT-WISE; prevents leakage across timepoints)
   # shuffle & split (PATIENT-GROUPED, targets are in IMAGES/ROWS)
    rng = np.random.default_rng(seed)

    # stable patient list then shuffle for reproducibility
    patients = np.array(sorted(df["patient_id"].unique()))
    rng.shuffle(patients)

    # count how many images (rows) each patient has
    counts = df["patient_id"].value_counts().to_dict()

    test_target = int(test_samples_per_group)  # now means images, not patients
    val_target  = int(val_samples_per_group)

    test_ids, val_ids, train_ids = [], [], []
    test_imgs = val_imgs = 0

    i = 0
    # 1) fill TEST until >= test_target images
    while i < len(patients) and test_imgs < test_target:
        pid = patients[i]
        test_ids.append(pid)
        test_imgs += counts.get(pid, 0)
        i += 1

    # 2) fill VAL until >= val_target images (continuing from where test ended)
    while i < len(patients) and val_imgs < val_target:
        pid = patients[i]
        val_ids.append(pid)
        val_imgs += counts.get(pid, 0)
        i += 1

    # 3) remaining patients are TRAIN
    train_ids = list(patients[i:])

    # Optional: limit TRAINING size by images (still patient-grouped)
    if train_samples_total is not None:
        train_target = int(train_samples_total)
        kept, kept_imgs = [], 0
        for pid in train_ids:
            if kept_imgs >= train_target:
                break
            kept.append(pid)
            kept_imgs += counts.get(pid, 0)
        train_ids = kept

    # build split dfs
    test_df  = df[df["patient_id"].isin(test_ids)].copy()
    val_df   = df[df["patient_id"].isin(val_ids)].copy()
    train_df = df[df["patient_id"].isin(train_ids)].copy()

    total = len(df)

    assert set(test_df["patient_id"]).isdisjoint(val_df["patient_id"])
    assert set(test_df["patient_id"]).isdisjoint(train_df["patient_id"])
    assert set(val_df["patient_id"]).isdisjoint(train_df["patient_id"])



    os.makedirs(directory_name, exist_ok=True)
    test_csv  = os.path.join(directory_name, "test_set.csv")
    val_csv   = os.path.join(directory_name, "val_set.csv")
    train_csv = os.path.join(directory_name, "train_set.csv")
    cols = ["img","seg","t2f"]
    test_df[cols].to_csv(test_csv, index=False)
    val_df[cols].to_csv(val_csv, index=False)
    train_df[cols].to_csv(train_csv, index=False)

    print(
        f"✅ Patient-grouped split complete — Total rows: {total} | "
        f"Test: {len(test_df)} (target≥{test_target}), "
        f"Val: {len(val_df)} (target≥{val_target}), "
        f"Train: {len(train_df)}"
    )


    # default transforms — ensure tensors, not lists/paths
    keys = ["img","t2f","seg"]
    def _default_tx():
        return Compose([
            LoadImaged(keys=keys, ensure_channel_first=True),
            EnsureTyped(keys=["img", "t2f"], dtype=torch.float32),
            EnsureTyped(keys=["seg"], dtype=torch.int64),
        ])

    train_transforms = train_transforms or _default_tx()
    val_transforms   = val_transforms   or _default_tx()
    test_transforms  = test_transforms  or _default_tx()

    def _to_monai_list(frame: pd.DataFrame):
        return [{"img": r["img"], "t2f": r["t2f"], "seg": r["seg"]} for _, r in frame.iterrows()]


    ds_train = CacheDataset(_to_monai_list(train_df), train_transforms, cache_rate=cache_rate, num_workers=num_workers)
    ds_val   = CacheDataset(_to_monai_list(val_df),   val_transforms,   cache_rate=cache_rate, num_workers=num_workers)
    ds_test  = CacheDataset(_to_monai_list(test_df),  test_transforms,  cache_rate=cache_rate, num_workers=num_workers)

    # IMPORTANT: use MONAI's list_data_collate
    train_loader = ThreadDataLoader(ds_train, batch_size=batch_size, shuffle=True,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)
    val_loader   = ThreadDataLoader(ds_val,   batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)
    test_loader  = ThreadDataLoader(ds_test,  batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, collate_fn=monai_list_data_collate)

    print(f"📦 CacheDataset sizes — Train: {len(ds_train)}, Val: {len(ds_val)}, Test: {len(ds_test)}")
    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader

# load_last_model utility

def load_last_model(
    model,
    optimizer_class,
    optimizer_params,
    scheduler_class,
    scheduler_params,
    directory_name,
    map_location=None,
    # --- NEW controls ---
    warm_start_ckpt="/home/tasneem4/projects/def-rmsouza/tasneem4/swinunetr_multitask_jointTF/last_model.pth",
    do_warm_start=True,
    warm_start_flag_name=".warmstart_done",
    head_key_substrings=("out", "output", "final", "logits", "head", "classifier", "seg"),
    resume_if_task_last_exists=True,
):
    """
    Behavior:
      1) If task checkpoint exists in directory_name/last_model.pth and resume_if_task_last_exists=True:
         -> RESUME (load model + optimizer + scheduler + epoch+1).
      2) Else if do_warm_start=True and warm_start_ckpt exists and warm-start flag not present:
         -> WARM-START ONCE (load weights excluding head, reset optimizer/scheduler, start_epoch=1, create flag).
      3) Else:
         -> Start from scratch (new optimizer/scheduler).
    """

    if map_location is None:
        map_location = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task_last_path = os.path.join(directory_name, "last_model.pth")
    warm_flag_path = os.path.join(directory_name, warm_start_flag_name)

    # -------------------------
    # (1) RESUME (same task)
    # -------------------------
    if resume_if_task_last_exists and os.path.exists(task_last_path):

        checkpoint = torch.load(task_last_path, map_location=map_location)

        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        # strip "module." if present
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=False)

        optimizer = optimizer_class(model.parameters(), **optimizer_params)
        scheduler = scheduler_class(optimizer, **scheduler_params)

        # load optimizer/scheduler state if present
        if isinstance(checkpoint, dict):
            if "optimizer" in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                except Exception as e:
                    print(f"[Resume] optimizer state not loaded: {e}", flush=True)

            if "scheduler" in checkpoint:
                try:
                    scheduler.load_state_dict(checkpoint["scheduler"])
                except Exception as e:
                    print(f"[Resume] scheduler state not loaded: {e}", flush=True)

        start_epoch = int(checkpoint.get("epoch", 0)) + 1 if isinstance(checkpoint, dict) else 1
        epochs_list = checkpoint.get('epochs_list', list(range(1, start_epoch)))         
#        last_val_loss = checkpoint.get("val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")
#        best_val_loss = checkpoint.get("best_val_loss", float("inf")) if isinstance(checkpoint, dict) else float("inf")
        last_val_loss = checkpoint.get("val_loss", float("inf"))
        last_val_dice = checkpoint.get("val_dice", -1.0)
        best_dice_score = checkpoint.get("best_dice_score", -1.0)

        print(f"[Resume] Loaded task checkpoint: {task_last_path}", flush=True)
        print(f"[Resume] Next epoch: {start_epoch}", flush=True)

#        return model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss
        return model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score

    # -------------------------
    # (2) WARM-START ONCE (new task)
    # -------------------------
    if do_warm_start and (not os.path.exists(warm_flag_path)) and os.path.exists(warm_start_ckpt):
        checkpoint = torch.load(warm_start_ckpt, map_location="cpu", weights_only=False)

        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        # strip "module." if present
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        # FILTER OUT HEAD KEYS
        filtered = {}
        skipped = []
        for k, v in state_dict.items():
            lk = k.lower()
            if any(s in lk for s in head_key_substrings):
                skipped.append(k)
                continue
            filtered[k] = v

        missing, unexpected = model.load_state_dict(filtered, strict=False)

        # reset optimizer/scheduler for the new task
        optimizer = optimizer_class(model.parameters(), **optimizer_params)
        scheduler = scheduler_class(optimizer, **scheduler_params)

        # warm-start means: start at epoch 1
        start_epoch = 1
        last_val_loss = float("inf")
        last_val_dice = float("-1.0")
        best_dice_score = float("-1.0")

        # create flag so warm-start doesn't happen again for this directory/task
        os.makedirs(directory_name, exist_ok=True)
        with open(warm_flag_path, "w") as f:
            f.write("warmstart_done\n")

        print(f"[WarmStart] Loaded pretrained weights from: {warm_start_ckpt}", flush=True)
        print(f"[WarmStart] Skipped head params: {len(skipped)}", flush=True)
        if skipped:
            print(f"[WarmStart] Example skipped keys: {skipped[:8]}", flush=True)
        if missing:
            print(f"[WarmStart] Missing keys (expected): {missing[:10]} ...", flush=True)
        if unexpected:
            print(f"[WarmStart] Unexpected keys: {unexpected[:10]} ...", flush=True)

        return model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score

    # -------------------------
    # (3) START FROM SCRATCH
    # -------------------------
    print("[Init] No task checkpoint to resume and warm-start not applied. Starting from scratch.", flush=True)
    optimizer = optimizer_class(model.parameters(), **optimizer_params)
    scheduler = scheduler_class(optimizer, **scheduler_params)
    return model, optimizer, scheduler, 1, float("inf"), float("-1.0"), float("-1.0")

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

        #model.train()
        model.eval()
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



# -----------------------------
# Config utilities
# -----------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

# -----------------------------
# Factory helpers
# -----------------------------
def make_optimizer(model, cfg_opt: dict):
    name = cfg_opt.get("name", "Adam")
    lr = float(cfg_opt.get("lr", 1e-3))
    wd = float(cfg_opt.get("weight_decay", 0.0))

    if name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")


def make_scheduler(optimizer, cfg_sch: dict):
    name = cfg_sch.get("name", "StepLR")
    if name.lower() == "steplr":
        step_size = int(cfg_sch.get("step_size", 120))
        gamma = float(cfg_sch.get("gamma", 0.6))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif name.lower() == "cosineannealinglr":
        tmax = int(cfg_sch.get("t_max", 300))
        eta_min = float(cfg_sch.get("eta_min", 0.0))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tmax, eta_min=eta_min)
    else:
        raise ValueError(f"Unsupported scheduler: {name}")


# -----------------------------
# Main
# -----------------------------
def main(cfg: dict):
    # ---- seed ----
    # seed = int(cfg["run"].get("seed", 42))
    # set_seed(seed)

    # ---- directory/run paths ----
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)
    directory_name = os.path.abspath(directory_name)

    checkpoint_path = os.path.join(directory_name, "best_model.pth")
    last_model_path = os.path.join(directory_name, "last_model.pth")
    training_results_dir = os.path.join(directory_name, "training")
    os.makedirs(training_results_dir, exist_ok=True)

    print(f"[checkpoints] Will save here:\n  best: {checkpoint_path}\n  last: {last_model_path}")

    # ---- device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- model ----
    num_classes = int(cfg["run"].get("num_classes", 2))
    in_channels = int(cfg["model"].get("in_channels", 2))

    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=num_classes,
        use_checkpoint=bool(cfg["model"].get("use_checkpoint", True)),
    ).to(device)

    # Multi-GPU
    if bool(cfg["model"].get("multi_gpu", True)) and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # ---- optimizer / scheduler ----
    optimizer = make_optimizer(model, cfg["optimizer"])
    scheduler = make_scheduler(optimizer, cfg["scheduler"])
    max_epochs = int(cfg["run"].get("max_epochs", 300))
    print("LR type:", type(cfg["optimizer"]["lr"]), cfg["optimizer"]["lr"])
    # ---- warm start / resume ----
    ws = cfg.get("warm_start", {}) or {}
    opt_params = dict(cfg["optimizer"])
    opt_params.pop("name", None)
    opt_params["lr"] = float(opt_params["lr"])
    opt_params["weight_decay"] = float(opt_params.get("weight_decay", 0.0))

    sch_params = dict(cfg["scheduler"])
    sch_params.pop("name", None)
    if "step_size" in sch_params: sch_params["step_size"] = int(sch_params["step_size"])
    if "gamma" in sch_params: sch_params["gamma"] = float(sch_params["gamma"])
    model, optimizer, scheduler, start_epoch, last_val_loss, last_val_dice, best_dice_score = load_last_model(
        model=model,
        optimizer_class=optimizer.__class__,
        optimizer_params=opt_params,
        scheduler_class=scheduler.__class__,
        scheduler_params=sch_params,
        directory_name=directory_name,
        warm_start_ckpt=ws.get("ckpt"),
        do_warm_start=bool(ws.get("do_warm_start", False)),
        head_key_substrings=tuple(ws.get("head_key_substrings", ("out.conv.conv",))),
    )
    print(
        f"Starting at epoch {start_epoch} with "
        f"last val loss {last_val_loss:.4f}, "
        f"last val dice {last_val_dice:.4f}, "
        f"best dice {best_dice_score:.4f}"
    )
    #print(f"Starting at epoch {start_epoch} with last val loss {last_val_loss:.4f} and best val loss {best_val_loss:.4f}")

    # ---- data ----
    data_root = cfg["data"]["data_root"]
    matched_csv = os.path.join(data_root, cfg["data"]["matched_csv_name"])

    train_samples_total = int(cfg["data"]["train_samples_total"])


    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(
        directory_name=directory_name,
        full_data_path=matched_csv,
        test_samples_per_group=int(cfg["data"].get("test_samples_per_group", 15)),
        val_samples_per_group=int(cfg["data"].get("val_samples_per_group", 20)),
        train_samples_total=int(cfg["data"]["train_samples_total"]),
        num_workers=int(cfg["data"].get("num_workers", 0)),
        batch_size=int(cfg["data"].get("batch_size", 2)),
        cache_rate=cfg["data"].get("cache_rate", 1.0),
    )

    train_csv = os.path.join(directory_name, "train_set.csv")
    test_csv_path = os.path.join(directory_name, "test_set.csv")
    training_strategy = cfg.get("training", {}).get("training_strategy", None)
    strategy_schedule = cfg.get("training", {}).get("strategy_schedule", None)

    # ---- train ----
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        max_epochs=max_epochs,
        directory_name=directory_name,
        start_epoch=start_epoch,
        best_dice_score=best_dice_score,
        training_strategy=training_strategy,
        strategy_schedule=strategy_schedule,    
    )

    # ---- test ----
    sample_batch = next(iter(test_loader), None)
    if sample_batch:
        print(f"Sample batch keys: {list(sample_batch.keys())}")
    else:
        print("Test loader is empty or not loading data correctly.")

    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv=test_csv_path,
    )

    print("All done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # Auto-fill: if wandb.project is null, set it to directory_name
    if cfg.get("wandb", {}).get("project", None) in (None, "null"):
        cfg["wandb"]["project"] = cfg["run"]["directory_name"]



    # W&B init
    wb = cfg.get("wandb", {}) or {}
    if wb.get("enabled", True):
        if wandb.run is None:
            wandb.init(
                project=wb["project"],
                name=wb.get("run_name", None),
                mode=wb.get("mode", "offline"),
                config=cfg,  # logs full config
                settings=wandb.Settings(start_method="offline" if wb.get("mode", "offline") == "offline" else "thread"),
            )

    main(cfg)