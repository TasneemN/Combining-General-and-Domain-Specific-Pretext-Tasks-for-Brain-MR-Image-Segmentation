# Cortical parcellation

Cortical parcellation on Mindboggle-101 (DKT protocol, 63 classes), input T1w
(1 channel). Training-set sizes in the paper: 10 to 65. The same config is
used for pretrained runs and for training from scratch
(`pretrained_ckpt: null`).

## Run

From the repository root:

```bash
uv run python run_train.py --config downstream/cortical/config.yaml
uv run python run_test.py  --config downstream/cortical/config.yaml
```

## Files

| file | what it does |
|---|---|
| `config.yaml` | what changes between runs (see below) |
| `main.py` | fixed settings, model, warm start from the pretext checkpoint, then train or test |
| `load_data.py` | reads the data CSV and makes the train / val / test split |
| `transforms.py` | MONAI preprocessing and augmentation |
| `train.py` | training loop (Dice loss), saves `best_model.pth` and `last_model.pth` |
| `testfunction.py` | evaluation on the test split, saves the predicted segmentations as NIfTI and per-case and overall metric CSVs |

## Config

```yaml
run_name: ...          # run folder (checkpoints, split CSVs, results) and W&B project
data_csv: ...          # list of images and labels
train_samples: ...     # training-set size
pretrained_ckpt: ...   # pretext checkpoint; null = train from scratch
training_strategy: all # all | decoder_head | head (which layers are trained)
reinit_layers: [...]   # layers not loaded from pretrained_ckpt (start from random init)
wandb: true            # log to Weights & Biases
```

The defaults are the settings used in the paper: the whole network is
trained (`all`), and the decoder and output head are reinitialized.
`decoder_head` freezes the encoder and trains the decoder and output head;
`head` trains the output head only.

All other settings (epochs, optimizer, batch size, split sizes) are fixed in
`main.py`. The test run rebuilds the same split and loads
`<run_name>/best_model.pth`.
