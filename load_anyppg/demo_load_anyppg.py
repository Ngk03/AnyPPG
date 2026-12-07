"""Extract a PPG embedding with the released AnyPPG encoder."""

from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from load_anyppg.encoder import load_anyppg_encoder


def main() -> None:
    device = "cuda"
    encoder = load_anyppg_encoder(device=device)

    # A synthetic 10-second pulse waveform at 125 Hz.
    time = torch.arange(1250, dtype=torch.float32, device=device) / 125
    ppg = torch.sin(2 * torch.pi * 1.2 * time)
    ppg += 0.3 * torch.sin(2 * torch.pi * 2.4 * time)
    ppg = (ppg - ppg.mean()) / ppg.std(unbiased=False)

    with torch.inference_mode():
        embedding = encoder(ppg.reshape(1, 1, -1))

    print(f"Output shape: {tuple(embedding.shape)}")


if __name__ == "__main__":
    main()
