# Inpainting pretext task

General pretext task: 12 cubes of 32³ voxels are removed from the image and
the network reconstructs them. The loss includes an AlexNet perceptual term
(the AlexNet weights are cached in `run.torch_home` when set).

## Run

From the repository root:

```bash
uv run python run_train.py --config pretext/inpainting/config.yaml
uv run python run_test.py  --config pretext/inpainting/config.yaml
```

## Modality

The config starts with the settings that both modalities share. The `t1w:`
and `t1w_flair:` blocks hold the settings that differ (run folder, data CSV,
input channels). Set `modality:` to choose one. In the code files, functions
that differ between the two modalities end in `_t1w` or `_t1w_flair`, and
`main.py` calls the version that matches `modality:`.

## Files

| file | what it does |
|---|---|
| `config.yaml` | settings; `modality:` picks `t1w` (1 channel) or `t1w_flair` (2 channels) |
| `main.py` | builds the model and data, then trains or tests |
| `load_data.py` | reads the data CSV and makes the train / val / test split |
| `transforms.py` | MONAI preprocessing and augmentation |
| `loss.py` | loss functions |
| `train.py` | training loop, saves checkpoints |
| `testfunction.py` | evaluation on the test split |
| `plot_age_distribution.py` | plots the age distribution of the split |

## Output

The run folder (`run.directory_name`) holds the split CSVs, `best_model.pt`
and `last_model.pt`, and the test results. Training resumes from
`last_model.pt` if it exists. Use `best_model.pt` as `pretrained_ckpt` in a
downstream config.
