# Combining General and Domain-Specific Pretext Tasks for Brain MR Image Segmentation

Code for the paper by Tasneem Nasser, Susanne Schmid, Roberto Souza and
Naser El-Sheimy
([arXiv:2609.30708](https://arxiv.org/abs/2609.30708)).

A SwinUNETR (MONAI) is first pretrained on a self-supervised pretext task.
It is then fine-tuned on a downstream brain MR segmentation task.

| | task | input |
|---|---|---|
| pretext | inpainting (general): 12 cubes of 32³ voxels are removed and reconstructed, with an AlexNet perceptual loss | T1w or T1w+FLAIR |
| pretext | voxel-wise brain age (domain-specific) | T1w or T1w+FLAIR |
| pretext | multitask: inpainting + brain age, two heads, weights 100 : 1 | T1w or T1w+FLAIR |
| downstream | MS lesion segmentation (MSLesSeg) | T1w+FLAIR |
| downstream | stroke lesion segmentation (ATLAS v2.0, chronic) | T1w |
| downstream | cortical parcellation (Mindboggle-101, DKT, 63 classes) | T1w |

All images are 1 mm, scaled to [0, 1], with 128³ patches.

## Paper details

Voxel-wise brain age prediction is used as a domain-specific self-supervised
pretext task and compared with image inpainting, a general pretext task. A
multitask model learns both on a shared SwinUNETR. It generally outperforms
single-task pretraining and training from scratch, most clearly when few
labelled scans are available.

**Pretraining data**
- T1w+FLAIR (used for MS): Calgary Normative Study, 423 / 122 / 63 scans
  (train / val / test). FLAIR is rigidly registered to T1w.
- T1w (used for stroke and cortical): 1,710 scans from CORR, IXI, ABIDE I
  and II, OASIS-1, ADNI, Cam-CAN, Calgary-Campinas and CNS, 1,025 / 428 / 257.

**Pretext tasks**
- Inpainting: 12 cubes of 32³ voxels removed per 128³ patch (about 19% of
  the volume), AlexNet perceptual loss.
- Brain age: voxel-wise MAE; integer noise in [-2, 2] years is added to the
  target age during training.
- Multitask: λ_inpainting = 100, λ_age = 1.
- Adam, lr 1e-3, weight decay 1e-4, StepLR (inpainting step 70, γ 0.8;
  brain age step 150, γ 0.6; multitask step 150, γ 0.8).

**Downstream tasks**

| task | data | val / test | training-set sizes |
|---|---|---|---|
| MS lesions | MSLesSeg | 20 / 15 | 11, 22, 30, 42, 50, 58 |
| stroke lesions | ATLAS v2.0, chronic | 50 / 100 | 10, 20, 50, 100 to 400 (steps of 50) |
| cortical parcellation | Mindboggle-101, DKT | 15 / 20 | 10, 25, 45, 65 |

Fine-tuning uses Adam (lr 1e-3, weight decay 1e-4) with StepLR for 300
epochs. For MS, every pretrained model has its decoder reinitialized and the
whole network is fine-tuned. For stroke and cortical, the multitask model is
reported both with all layers fine-tuned and with the decoder reinitialized.

## Repository layout

Each task has its own folder, which holds all of that task's code, its
config and a short README.

```
run_train.py      trains the task named in a config
run_test.py       tests it (use the same config)
pretext/
  brain_age/      config.yaml (SwinUNETR), config_unet.yaml, config_unetr.yaml (baselines)
  inpainting/     config.yaml
  multitask/      config.yaml
downstream/
  ms/             config.yaml
  stroke/         config.yaml
  cortical/       config.yaml (pretrained or from scratch)
```

Every task folder also contains `main.py`, `train.py`, `testfunction.py`,
`load_data.py`, `transforms.py` and a `README.md`. Pretext folders also hold
`loss.py`.

## Setup (uv)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). `uv.lock` pins the exact versions used (e.g. torch 2.10.0, MONAI 1.5.2, wandb 0.25.0).

```bash
git clone https://github.com/TasneemN/Combining-General-and-Domain-Specific-Pretext-Tasks-for-Brain-MR-Image-Segmentation.git
cd Combining-General-and-Domain-Specific-Pretext-Tasks-for-Brain-MR-Image-Segmentation
uv sync --locked        # creates .venv from uv.lock
```

All commands below are run with `uv run python ...`, so they use this environment.
## Usage

```bash
uv run python run_train.py --config pretext/multitask/config.yaml
uv run python run_test.py  --config pretext/multitask/config.yaml

uv run python run_train.py --config downstream/ms/config.yaml
uv run python run_test.py  --config downstream/ms/config.yaml
```

The test run rebuilds the same data split and evaluates the best checkpoint
saved in the run folder.

**Pretext configs.** Set `modality: t1w` (1 input channel) or
`modality: t1w_flair` (2 channels). Settings shared by both modalities are at
the top of the config. Settings that differ, such as the run folder, data CSV
and number of channels, are in the `t1w:` and `t1w_flair:` blocks.

**Downstream configs** hold only what changes between runs:

```yaml
run_name: ...          # run folder and W&B project
data_csv: ...          # list of images and labels
train_samples: 58      # training-set size
pretrained_ckpt: ...   # pretext checkpoint; null = train from scratch
training_strategy: all # all | decoder_head | head (which layers are trained)
reinit_layers: [...]   # layers not loaded from the checkpoint (random init)
```

`reinit_layers` has two ready options in each config: the whole decoder plus
output head, or the output layer only. Switch by moving the `#`.

All other settings are fixed in each task's `main.py`.

Before running, replace every `/path/to/...` with your own paths. The T1w
multitask run saves `best_model.pth`; the other pretext runs save
`best_model.pt`. Point `pretrained_ckpt` to the file you want.

## Citation

```bibtex
@article{nasser2026combining,
  title   = {Combining General and Domain-Specific Pretext Tasks for Brain MR Image Segmentation},
  author  = {Nasser, Tasneem and Schmid, Susanne and Souza, Roberto and El-Sheimy, Naser},
  journal = {arXiv preprint arXiv:2609.30708},
  year    = {2026}
}
```

## Acknowledgements

This work was supported by NSERC, the Canada Research Chairs program and the
Digital Research Alliance of Canada.
