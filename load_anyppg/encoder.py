"""Load the released 512-dimensional AnyPPG PPG encoder."""

from pathlib import Path

import torch

from .resnet1d import Net1D


DEFAULT_CHECKPOINT = Path(__file__).resolve().with_name("anyppg_ckpt.pth")


def load_anyppg_encoder(
    checkpoint: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
) -> Net1D:
    """Load a PPG encoder state dict and return the encoder in evaluation mode."""
    checkpoint_path = DEFAULT_CHECKPOINT if checkpoint is None else Path(checkpoint)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    encoder = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1.0,
        filter_list=[64, 160, 160, 400, 400, 512],
        m_blocks_list=[2, 2, 2, 3, 3, 1],
        kernel_size=3,
        stride=2,
        groups_width=16,
        use_bn=True,
        use_do=True,
        verbose=False,
    )
    encoder.load_state_dict(state_dict)
    return encoder.to(device).eval()
