"""
Test one task (after run_train.py has finished, with the SAME config).

    uv run python run_test.py --config pretext/brain_age/config.yaml  (or downstream/ms/config.yaml)

It rebuilds the model, rebuilds the same data split (the split code is
deterministic), and calls the task's test function, which loads the best
checkpoint from the run folder by itself.
"""
import argparse

from run_train import load_task, start_wandb

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="the same yaml file used for training")
    args = parser.parse_args()

    cfg, task_main = load_task(args.config)
    start_wandb(cfg)
    task_main.run(cfg, "test")
