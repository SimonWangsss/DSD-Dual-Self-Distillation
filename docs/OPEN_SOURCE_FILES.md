# Open-source Packaging Notes

This repository should publish the reproducible source code and recipes, not local experiment artifacts.

## Recommended files to keep

- `README.md`
- `requirements.txt`
- `environment.yml`
- `add_data.sh`, `add_interference.py`, `add_sound_event.py`, `verify.py`
- `src/`
- `config/`
- `tools/`
- `tuning/`
- `scripts/train_dsd_audio_tagging.sh`
- `dev_set_zenodo.txt` and `eval_set_zenodo.txt`, if present

## Key files for the M2D dual self-distillation work

- `config/label/dsd_m2dat_audio_tagging.yaml`
- `scripts/train_dsd_audio_tagging.sh`
- `src/models/m2dat/m2dat.py`
- `src/training/lightningmodule/audio_tagging.py`
- `src/training/callbacks/kd_schedule.py`
- `src/datamodules/datamodule.py`
- `src/datamodules/dataset/s5/dataset_s5.py`

## Files to exclude from GitHub

- `data/`
- `workspace/`
- `checkpoint/`
- `upload/`
- `evaluation_out/`
- `dcase2025_task4_evaluator/` local data/results checkout
- `*.ckpt`, `*.pth`, `*.pt`
- `*.log`
- `events.out.tfevents.*`
- `wandb/`, `tf_logs/`, `logs/`
- generated figures such as `attention_heads*/` and `t-SNE/`

## Uploading weights

GitHub git history is not a good place for trained checkpoints. If you want to release `upload/m2dat.ckpt` or the best checkpoint from `workspace/label/dsd_m2dat`, upload it as a GitHub Release asset or to Hugging Face/Zenodo, then add the download URL to `README.md`.

## Suggested GitHub workflow

1. Create a new empty GitHub repository under your own account.
2. Add it as a new remote, for example:
   ```bash
   git remote add github git@github.com:<user>/<repo>.git
   ```
3. Push the cleaned branch:
   ```bash
   git push -u github opensource-release:main
   ```
