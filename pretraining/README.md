# Pretraining

Reference scripts for ECG-guided contrastive pretraining (AnyPPG) and PPG-only baselines (SimCLR and BYOL).

| Method | Training entry point | Launcher |
| --- | --- | --- |
| AnyPPG | [main.py](anyppg/main.py) | [run_experiment.sh](anyppg/run_experiment.sh) |
| SimCLR | [main.py](simclr/main.py) | [run_experiment.sh](simclr/run_experiment.sh) |
| BYOL | [main.py](byol/main.py) | [run_experiment.sh](byol/run_experiment.sh) |

Pretraining expects LMDB chunks from [preprocessing](../preprocessing/README.md) (`train/`, `valid/`, and `test/` splits of paired 10-second windows at 125 Hz PPG and 500 Hz ECG). AnyPPG additionally requires a frozen single-lead [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder) checkpoint (`--ecgfounder-checkpoint`, not bundled here). Adjust GPU settings and paths in the launcher scripts for your environment.
