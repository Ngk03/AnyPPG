import os
import argparse
from pathlib import Path


PREPROCESSING_DIR = Path(__file__).resolve().parents[2] / "preprocessing"
DATASET_DIRS = {
    "pulsedb": "pulsedb/Chunk_PulseDB",
    "mesa": "mesa/Chunk_MESA",
    "hsp": "hsp/Chunk_HSP",
    "mcmed": "mc_med/Chunk_MCMED",
    "cfs": "cfs/Chunk_CFS",
}


def parse_args():
    parser = argparse.ArgumentParser(
        prog='AnyPPG',
        description='Pretraining PPG-ECG CLIP',
    )
    
    parser.add_argument('--memo', default='default_run', type=str, help='Experiment memo')
    parser.add_argument('--config_path', default=None, type=str, help='Config path (optional)')
    # Dataset args
    parser.add_argument('--data_dir', '--data-dir', default=str(PREPROCESSING_DIR),
                        help='Root containing the dataset subdirectories under preprocessing/')
    parser.add_argument('--datasets', nargs='+', choices=DATASET_DIRS, default=['pulsedb'],
                        help='Prepared datasets to use')
    parser.add_argument('--dataset-path', action='append', default=[], metavar='NAME=PATH',
                        help='Override one dataset directory containing train/, valid/ and test/ splits')
    parser.add_argument('--check-data', action='store_true',
                        help='Read one LMDB chunk per available split and exit without training')
    
    # Training args
    parser.add_argument('--save_log_dir', default='./logs', type=str, help='Log directory')
    parser.add_argument('--save_ckpt_dir', default='./checkpoints', type=str, help='Checkpoint directory')
    parser.add_argument('--save_result_dir', default='./results', type=str, help='Result directory')
    parser.add_argument('--save_ckpt_prefix', default='checkpoint', type=str, help='Prefix for checkpoints')
    
    parser.add_argument('--log_interval', default=10, type=int, help='Log interval (steps)')
    parser.add_argument('--save_interval', default=500, type=int, help='Save interval (steps)')
    
    parser.add_argument('--epochs', default=50, type=int, help='Number of epochs')
    parser.add_argument('--batch_size', default=2, type=int, help='LMDB chunks per batch per process')
    parser.add_argument('--lr', default=1e-4, type=float, help='Learning rate')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight decay')
    
    parser.add_argument('--resume_from_ckpt', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--ckpt_path', default=None, type=str, help='Checkpoint path to resume from')
    parser.add_argument('--ecgfounder-checkpoint',
                        help='Path to the pretrained single-lead ECGFounder checkpoint')
    
    parser.add_argument('--train', action='store_true', default=True, help='Run training')
    parser.add_argument('--mixed_precision', default='no', type=str, choices=['no', 'fp16', 'bf16'], help='Mixed precision training')
    
    # Model args
    parser.add_argument('--embed_dim', default=128, type=int, help='Embedding dimension')
    parser.add_argument('--emb_dropout', default=0.2, type=float, help='Dropout for embeddings')
    
    # WandB args
    parser.add_argument('--wandb_project', default='anyppg-kdd', type=str, help='WandB project name')
    parser.add_argument('--wandb_entity', default=None, type=str, help='WandB entity')
    
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch_size must be positive')
    return args

def get_default_config():
    """Returns a default OmegaConf configuration."""
    from omegaconf import OmegaConf

    conf = OmegaConf.create({
        'dataset': {
            'chunk_size': 512,  # Default number of windows packed by preprocessing
        },
        'dataloader': {
            'num_workers': 8,
            'pin_memory': True,
        },
        'training': {
            'optimizer': 'adamw',
            'scheduler': 'cosine',
            'num_warmup_steps': 5000,
            'gradient_accumulation_steps': 1,
            'clip_grad_norm': True,
            'max_grad_norm': 1.0,
            'seed': 42,
        },
        'model': {
            'embed_dim': 128,
            'emb_dropout': 0.2
        }
    })
    return conf

def main():
    args = parse_args()
    
    # Use the packaged preprocessing layout by default and accept externally prepared chunks.
    data_root = Path(args.data_dir).expanduser()
    dataset_paths = {name: data_root / subdirectory for name, subdirectory in DATASET_DIRS.items()}
    for override in args.dataset_path:
        name, separator, path = override.partition('=')
        if not separator or name not in args.datasets or not path:
            raise SystemExit(f"Invalid --dataset-path {override!r}. Use NAME=PATH for a selected dataset.")
        dataset_paths[name] = Path(path).expanduser()

    from dataset import ChunkDataset

    splits = {'train': [], 'valid': [], 'test': []}
    for name in dict.fromkeys(args.datasets):
        dataset_path = dataset_paths[name]
        for split, datasets in splits.items():
            dataset = ChunkDataset(str(dataset_path), split=split, dataset=name, norm_data=True)
            if not len(dataset):
                if split == 'train':
                    raise SystemExit(f"No training LMDB chunks at {dataset_path / split} for {name}. "
                                     "Prepare the dataset or adjust --data-dir/--dataset-path.")
                continue
            if args.check_data:
                try:
                    _, ppg, ecg = dataset[0]
                except Exception as error:
                    raise SystemExit(f"Unable to read {name}/{split} at {dataset_path}: {error}") from error
                if (ppg.shape != (len(ecg), 1, 1250) or ecg.shape != (len(ppg), 1, 5000)
                        or not ppg.isfinite().all() or not ecg.isfinite().all()):
                    raise SystemExit(f"Invalid {name}/{split} chunk at {dataset_path}. Expected paired "
                                     f"finite PPG (N, 1, 1250) and ECG (N, 1, 5000), "
                                     f"got {tuple(ppg.shape)} and {tuple(ecg.shape)}.")
                print(f"{name}/{split}: {len(dataset)} LMDB chunks, checked {len(ppg)} paired windows")
            datasets.append(dataset)

    if args.check_data:
        return

    from framework import CLIP, PPGEncoderConfig, ECGFounderConfig

    if args.ckpt_path is not None:
        checkpoint_path = Path(args.ckpt_path).expanduser()
        if not checkpoint_path.is_file():
            raise SystemExit(f"AnyPPG training checkpoint not found at {checkpoint_path}.")
        args.ckpt_path = str(checkpoint_path)

    ecg_conf = ECGFounderConfig()
    if args.ecgfounder_checkpoint is not None:
        ecg_conf.ckpt_path = args.ecgfounder_checkpoint
    else:
        ecg_conf.anyppg_ckpt_path = args.ckpt_path
    if ecg_conf.anyppg_ckpt_path is None and not Path(ecg_conf.ckpt_path).expanduser().is_file():
        raise SystemExit(f"ECGFounder checkpoint not found at {ecg_conf.ckpt_path}. "
                         "Supply the single-lead pretrained checkpoint with --ecgfounder-checkpoint.")

    from omegaconf import OmegaConf
    from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
    from transformers import get_scheduler
    from trainer import Trainer
    from utils import get_logger, create_optimizer

    # Load default config and merge with file config if provided
    cfg = get_default_config()
    if args.config_path:
        file_cfg = OmegaConf.load(Path(args.config_path).expanduser())
        cfg = OmegaConf.merge(cfg, file_cfg)
    
    # Merge model args into config
    cfg.model.embed_dim = args.embed_dim
    cfg.model.emb_dropout = args.emb_dropout

    # Merge args into config for logging
    cfg = OmegaConf.merge(cfg, {'Arguments': vars(args)})

    train_ds = ConcatDataset(splits['train'])
    valid_ds = ConcatDataset(splits['valid']) if splits['valid'] else None
    test_ds = ConcatDataset(splits['test']) if splits['test'] else None

    print(f"Train dataset size: {len(train_ds)}")
    if valid_ds: print(f"Valid dataset size: {len(valid_ds)}")

    sampler = RandomSampler(train_ds)
    collate_fn = ChunkDataset.collate_fn
    
    batch_size = args.batch_size
    num_workers = cfg.dataloader.num_workers
    pin_memory = cfg.dataloader.pin_memory

    train_dl = DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers, 
                          pin_memory=pin_memory, sampler=sampler, collate_fn=collate_fn)
    
    valid_dl = DataLoader(valid_ds, batch_size=batch_size, num_workers=num_workers, 
                          pin_memory=pin_memory, collate_fn=collate_fn) if valid_ds else None
    
    test_dl = DataLoader(test_ds, batch_size=batch_size, num_workers=num_workers, 
                         pin_memory=pin_memory, collate_fn=collate_fn) if test_ds else None

    # --- Setup Directories ---
    store_name = f"{args.memo}_{cfg.training.optimizer}_{args.lr}_{batch_size}"
    log_dir = os.path.join(args.save_log_dir, store_name)
    os.makedirs(log_dir, exist_ok=True)
    
    # Save full config
    OmegaConf.save(config=cfg, f=os.path.join(log_dir, 'full_config.yaml'), resolve=True)
    
    logger = get_logger(log_dir)
    logger.info("=== Configuration ===")
    logger.info(OmegaConf.to_yaml(cfg=cfg))

    # --- Model Setup ---
    logger.info("Initializing CLIP Model...")
    ppg_conf = PPGEncoderConfig() 
    
    model = CLIP(
        ppg_cfg=ppg_conf,
        ecg_cfg=ecg_conf,
        emb_dim=cfg.model.embed_dim,
        emb_dropout=cfg.model.emb_dropout,
    )
    
    # --- Optimizer & Scheduler ---
    # Only optimize parameters that require grad
    optimizer = create_optimizer(
        cfg.training.optimizer, 
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )

    scheduler = get_scheduler(
        name=cfg.training.scheduler, 
        optimizer=optimizer, 
        num_warmup_steps=cfg.training.num_warmup_steps, 
        num_training_steps=args.epochs * len(train_dl)
    )

    # --- Trainer ---
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        epochs=args.epochs,
        logger=logger,
        store_name=store_name,
        save_ckpt_dir=args.save_ckpt_dir,
        save_result_dir=args.save_result_dir,
        train_loader=train_dl,
        valid_loader=valid_dl,
        test_loader=test_dl,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        save_ckpt_prefix=args.save_ckpt_prefix,
        scheduler=scheduler,
        resume_from_ckpt=args.resume_from_ckpt,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        clip_grad_norm=cfg.training.clip_grad_norm,
        max_grad_norm=cfg.training.max_grad_norm,
        seed=cfg.training.seed,
        ckpt_path=args.ckpt_path,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        config=OmegaConf.to_container(cfg, resolve=True),
        mixed_precision=args.mixed_precision
    )
    
    if args.train:
        trainer.train()

if __name__ == '__main__':
    main()
