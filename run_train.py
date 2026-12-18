"""
Train one task.

    uv run python run_train.py --config pretext/brain_age/config.yaml
    uv run python run_train.py --config downstream/ms/config.yaml

The config says which task to run (`task:`) and which modality
(`modality: t1w` = 1 channel, `modality: t1w_flair` = 2 channels).
  - pretext tasks: one folder and one config per task. The config has the
    settings both modalities share, then a `t1w:` block and a `t1w_flair:`
    block; the block named by `modality:` is added on top. main.py calls the
    T1w or the T1w+FLAIR version of the code to match.
  - downstream tasks: each has its own folder (downstream/ms, stroke,
    cortical) with its own train.py, testfunction.py, load_data.py,
    transforms.py, a main.py, and a short config.yaml.
This file only finds the right folder and calls run(cfg, "train") in its
main.py.
"""
import argparse
import importlib
import os
import sys

import yaml

# task name in the config  ->  folder that holds its code
TASK_FOLDERS = {
    # pretext tasks (both modalities in one folder)
    "brain_age": "pretext/brain_age",
    "inpainting": "pretext/inpainting",
    "multitask": "pretext/multitask",
    # downstream tasks: one folder each, with its own code and config
    "ms": "downstream/ms",              # MS lesions, T1w + FLAIR
    "stroke": "downstream/stroke",      # stroke lesions, T1w
    "cortical": "downstream/cortical",  # cortical parcellation, T1w
}
CHANNELS = {"t1w": 1, "t1w_flair": 2}


def add_block(base, block):
    """Copy the settings in `block` into `base` (nested sections are merged)."""
    for key, value in block.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            add_block(base[key], value)
        else:
            base[key] = value


def load_task(config_path):
    """Read the config, check it, and import main.py from the task folder."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # pretext configs: add the block for the chosen modality, drop the other one
    if cfg.get("modality") in CHANNELS and any(m in cfg for m in CHANNELS):
        chosen = cfg.get(cfg["modality"]) or {}
        for m in CHANNELS:
            cfg.pop(m, None)
        add_block(cfg, chosen)

    task = cfg["task"]
    if task not in TASK_FOLDERS:
        raise ValueError(f"task must be one of {list(TASK_FOLDERS)}, got {task!r}")
    folder = TASK_FOLDERS[task]

    if folder.startswith("pretext/"):
        modality = cfg["modality"]
        if modality not in CHANNELS:
            raise ValueError(f"modality must be t1w or t1w_flair, got {modality!r}")
        if int(cfg["model"]["in_channels"]) != CHANNELS[modality]:
            raise ValueError(
                f"modality {modality} needs model.in_channels = {CHANNELS[modality]}"
            )

    # Some losses download AlexNet weights (LPIPS). run.torch_home in the
    # config sets where they are cached (TORCH_HOME).
    torch_home = cfg.get("run", {}).get("torch_home")
    if torch_home:
        os.environ["TORCH_HOME"] = torch_home

    # The task files import each other by plain name (from train import *),
    # so the task folder goes first on the import path.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, folder))
    task_main = importlib.import_module("main")
    print(f"[run] task={task} folder={folder}")
    return cfg, task_main


def start_wandb(cfg):
    """Pretext tasks. (Each downstream main.py starts W&B itself.)"""
    import wandb
    if cfg["task"] in ("ms", "stroke", "cortical"):
        return

    wb = cfg.get("wandb", {}) or {}
    if wandb.run is None:
        wandb.init(
            project=wb.get("project") or os.path.basename(cfg["run"]["directory_name"]),
            name=wb.get("run_name"),
            # enabled: false -> "disabled" (wandb.log calls then do nothing)
            mode=wb.get("mode", "offline") if wb.get("enabled", True) else "disabled",
            config=cfg,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to a config.yaml in a task folder")
    args = parser.parse_args()

    cfg, task_main = load_task(args.config)
    start_wandb(cfg)
    task_main.run(cfg, "train")
    print("Training finished. Now run: uv run python run_test.py --config", args.config)
