# AnyPPG PPG encoder

The released checkpoint, `anyppg_ckpt.pth`, contains the pretrained PPG encoder. The encoder produces one 512-dimensional embedding per input window.

See the [Quickstart](../README.md#quickstart) for the demo.

## Load the encoder in Python

Prepare `ppg_windows` as a z-score-normalized `float32` tensor of shape `(batch, 1, samples)` at 125 Hz. A 10-second window contains 1,250 samples.

```python
import torch

from load_anyppg.encoder import load_anyppg_encoder

device = "cuda"
encoder = load_anyppg_encoder(device=device)
with torch.inference_mode():
    embeddings = encoder(ppg_windows.to(device))
```

Pass `checkpoint=path` to load a compatible AnyPPG encoder state dict.
