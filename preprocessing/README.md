# Data preprocessing

Reference preprocessing scripts from the paper, organized by dataset:

- [CFS](cfs/)
- [HSP](hsp/)
- [MC-MED](mc_med/)
- [MESA](mesa/)
- [PulseDB](pulsedb/)

Each directory follows four stages run from the repository root (`s1` extraction, `s2` signal processing and windowing, `s3` splitting, `s4` LMDB packaging) to prepare paired 10-second windows at 125 Hz (PPG) and 500 Hz (ECG) for [pretraining](../pretraining/README.md). Update local paths and script settings for your environment before running.
