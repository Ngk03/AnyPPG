# Downstream evaluation

Evaluate the [pretrained AnyPPG encoder](../load_anyppg/anyppg_ckpt.pth) on prepared PPG datasets.
Run these commands from the repository root on a CUDA GPU.

```bash
python -m pip install -r downstream_evaluation/requirements.txt
python downstream_evaluation/run_all.py --help
```

## PPG-DaLiA heart-rate regression

For this example, provide 8-second [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg-dalia) windows and heart-rate labels in `<data-root>/dalia/HRData/`.

| File | Arrays |
| --- | --- |
| `train.npz` | `PPG` and `HR` for the training split |
| `test.npz` | `PPG` and `HR` for the held-out split |

Use `PPG` of shape `(N, L)` or `(N, 1, L)` and `HR` of shape `(N,)` or `(N, 1)` in beats per minute. Set `--duration` to match the actual input window length in seconds.

```bash
python downstream_evaluation/run_all.py \
  --dataset dalia --task HRData --data-root /path/to/prepared-datasets \
  --output-dir /path/to/evaluation --duration 8
```

The command saves embeddings, test metrics, and predictions in `--output-dir`.

## Synthetic example

Generate synthetic PPG windows and run feature extraction, linear probing, and reporting.

```bash
example_dir="$(mktemp -d)"
python - "$example_dir" <<'PY'
from pathlib import Path
import sys

import numpy as np

task = Path(sys.argv[1]) / "dalia" / "HRData"
task.mkdir(parents=True)
rng = np.random.default_rng(42)
time = np.arange(1250) / 125
for split, count in (("train", 20), ("test", 8)):
    hr = rng.uniform(55, 105, size=count)
    ppg = np.sin(2 * np.pi * (hr[:, None] / 60) * time)
    ppg += 0.05 * rng.normal(size=ppg.shape)
    np.savez(task / f"{split}.npz", PPG=ppg.astype("float32"), HR=hr)
PY
python downstream_evaluation/run_all.py \
  --dataset dalia --task HRData --data-root "$example_dir" \
  --output-dir "$example_dir/output"
```

## Other prepared datasets

[`run_all.py`](run_all.py) defines the supported `--dataset` and `--task` names. Place `train.npz` and `test.npz` (or NPZ shards in `train/` and `test/`) under `<data-root>/<dataset>/<task>/`.
