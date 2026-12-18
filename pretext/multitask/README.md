# Multitask pretext task

Inpainting and voxel-wise brain age learned together by one SwinUNETR with
two output heads (`swinunetr.py`). Loss = 100 x inpainting + 1 x brain age
(`training.lambda_inpaint`, `training.lambda_age`).

## Run

From the repository root:

```bash
uv run python run_train.py --config pretext/multitask/config.yaml
uv run python run_test.py  --config pretext/multitask/config.yaml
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
| `swinunetr.py` | SwinUNETR with a reconstruction head and an age head |

## Output

- T1w: `best_model.pth` and `last_model.pth` in the run folder. The test uses
  the weights set by `test.weights` (`last` = the weights reported in the
  paper, `best` = `best_model.pth`).
- T1w+FLAIR: `best_model.pt` and `last_model.pt`; the test uses `best_model.pt`.

Training resumes from the last checkpoint if it exists.
