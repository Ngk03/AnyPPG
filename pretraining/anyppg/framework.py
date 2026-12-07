import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint 
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
try:
    from loss import CLIPLoss
except:
    from .loss import CLIPLoss

@dataclass
class ECGFounderConfig:
    ckpt_path: str = str(Path(__file__).resolve().parent / 'checkpoints/ECGFounder/checkpoint.pth')
    in_channels: int = 1
    base_filters: int = 64
    ratio: float = 1.0 
    filter_list: list = field(default_factory=lambda: [64, 160, 160, 400, 400, 1024, 1024])
    m_blocks_list: list = field(default_factory=lambda: [2, 2, 2, 3, 3, 4, 4])
    kernel_size: int = 16
    stride: int = 2
    groups_width: int = 16
    verbose: bool = False
    use_bn: bool = True
    use_do: bool = False
    anyppg_ckpt_path: Optional[str] = None
    
@dataclass
class PPGEncoderConfig:
    in_channels: int = 1
    base_filters: int = 64
    ratio: float = 1.0
    filter_list: list = field(default_factory=lambda: [64, 160, 160, 400, 400, 512])
    m_blocks_list: list = field(default_factory=lambda: [2, 2, 2, 3, 3, 1])
    kernel_size: int = 3
    stride: int = 2
    groups_width: int = 16
    use_bn: bool = True
    use_do: bool = True
    verbose: bool = False

def create_ecgfounder(cfg: ECGFounderConfig):
    checkpoint_path = Path(cfg.anyppg_ckpt_path or cfg.ckpt_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ECG encoder checkpoint not found: {checkpoint_path}")

    try:
        from backbone.ecgfounder import ECGNet1D
    except:
        from .backbone.ecgfounder import ECGNet1D
    model = ECGNet1D(
        in_channels=cfg.in_channels, 
        base_filters=cfg.base_filters, 
        ratio=cfg.ratio, 
        filter_list=cfg.filter_list, 
        m_blocks_list=cfg.m_blocks_list, 
        kernel_size=cfg.kernel_size, 
        stride=cfg.stride, 
        groups_width=cfg.groups_width,
        verbose=cfg.verbose, 
        use_bn=cfg.use_bn,
        use_do=cfg.use_do
    )
    try:
        if cfg.anyppg_ckpt_path is not None:
            state = torch.load(checkpoint_path, weights_only=True, map_location='cpu')['model_state_dict']
            state = {name.removeprefix('module.'): value for name, value in state.items()}
            encoder_params = {
                name.removeprefix('ecg_encoder.'): value
                for name, value in state.items()
                if name.startswith('ecg_encoder.')
            }
        else:
            # The upstream training checkpoint carries metadata alongside the state dict.
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
            params = checkpoint.get('state_dict', checkpoint)
            encoder_params = {name: value for name, value in params.items() if not name.startswith('dense.')}
        model.load_state_dict(encoder_params)
    except Exception as error:
        raise RuntimeError(f"Could not load the ECGFounder encoder from {checkpoint_path}: {error}") from error
    return model

def create_ppgencoder(cfg: PPGEncoderConfig):
    try:
        from backbone.resnet1d import Net1D
    except:
        from .backbone.resnet1d import Net1D
    model = Net1D(
        in_channels=cfg.in_channels, 
        base_filters=cfg.base_filters, 
        ratio=cfg.ratio, 
        filter_list=cfg.filter_list, 
        m_blocks_list=cfg.m_blocks_list, 
        kernel_size=cfg.kernel_size, 
        stride=cfg.stride, 
        groups_width=cfg.groups_width,
        verbose=cfg.verbose, 
        use_bn=cfg.use_bn,
        use_do=cfg.use_do
    )
    return model

class CLIP(nn.Module):
    def __init__(
        self, 
        ppg_cfg: PPGEncoderConfig,
        ecg_cfg: ECGFounderConfig,
        emb_dim: int = 128,
        emb_dropout: float = 0.2,
    ):
        super().__init__()
        
        self.ppg_encoder = create_ppgencoder(ppg_cfg)
        self.ecg_encoder = create_ecgfounder(ecg_cfg)
        
        for param in self.ecg_encoder.parameters():
            param.requires_grad = False
        
        self.ecg_encoder.eval()
        
        ppg_dim = ppg_cfg.filter_list[-1]
        ecg_dim = ecg_cfg.filter_list[-1]
        
        self.emb_dropout = nn.Dropout(emb_dropout)
        
        self.ppg_projector = nn.Sequential(
            nn.Linear(ppg_dim, ppg_dim),
            nn.BatchNorm1d(ppg_dim),
            nn.GELU(),
            nn.Linear(ppg_dim, emb_dim)
        )
        self.ecg_projector = nn.Sequential(
            nn.Linear(ecg_dim, ecg_dim),
            nn.BatchNorm1d(ecg_dim),
            nn.GELU(),
            nn.Linear(ecg_dim, emb_dim)
        )
        
        self.clip_loss = CLIPLoss(temperature_init=0.07)

    def train(self, mode=True):
        super().train(mode)
        self.ecg_encoder.eval()
        return self

    def forward(self, ppg: torch.Tensor, ecg: torch.Tensor):
        
        ppg_feat = self.ppg_encoder(ppg) 
        
        def run_ecg(x):
            return self.ecg_encoder(x)
        ecg_feat = checkpoint(run_ecg, ecg, use_reentrant=False)
        
        if ppg_feat.dim() == 3: ppg_feat = ppg_feat.mean(dim=-1)
        if ecg_feat.dim() == 3: ecg_feat = ecg_feat.mean(dim=-1)
        
        ppg_feat_dropped = self.emb_dropout(ppg_feat)
        
        ppg_clip = self.ppg_projector(ppg_feat_dropped)
        ecg_clip = self.ecg_projector(ecg_feat) 
        
        ppg_clip = F.normalize(ppg_clip, dim=-1)
        ecg_clip = F.normalize(ecg_clip, dim=-1)
        
        loss_clip = self.clip_loss(ppg_clip, ecg_clip)

        with torch.no_grad():
            current_temp = 1.0 / self.clip_loss.logit_scale.exp()

        return {
            "loss_clip": loss_clip,
            "temperature": current_temp,
            "ppg_feat": ppg_feat
        }
