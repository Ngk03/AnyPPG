from pathlib import Path
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.signal import resample
import torch.multiprocessing as mp
from typing import Tuple, List, Dict
from numpy.typing import NDArray

if __package__:
    from .get_model import get_model
else:
    from get_model import get_model


def read_known_npz_data(path: str, signal_key: str, label_key: str) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
    with np.load(path) as data:
        signals, labels = data[signal_key], data[label_key]

    if labels.ndim == 0:
        labels = labels.reshape(1)
    return signals, labels


def extract_split_embeddings(
    model_name: str,
    model: nn.Module,
    dataset_dir: Path,
    data_name: str,
    split: str,
    signal_key: str,
    label_key: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    save_dir: Path,
    target_sr: int = 125,
    target_duration: int = 10,
    progress_bar: tqdm = None
):
    split_dir = dataset_dir / data_name
    split_file = split_dir / f"{split}.npz"
    data_paths = [split_file] if split_file.is_file() else sorted((split_dir / split).glob("*.npz"))
    if not data_paths:
        raise FileNotFoundError(f"No input found at {split_file} or in {split_dir / split}/")

    signal_parts, label_parts = [], []
    for path in data_paths:
        signals, labels = read_known_npz_data(str(path), signal_key, label_key)
        if labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels.reshape(-1)
        if signals.ndim == 1 and len(labels) == 1:
            signals = signals[np.newaxis, :]
        if signals.ndim == 2:
            signals = signals[:, np.newaxis, :]
        if signals.ndim == 0 or len(signals) != len(labels):
            raise ValueError(f"Mismatched sample and label counts in {path}")
        if len(signals):
            signal_parts.append(signals)
            label_parts.append(labels)

    if not signal_parts:
        raise ValueError(f"No samples in the {split} split: {split_dir}")
    sigs = np.concatenate(signal_parts, axis=0) if len(signal_parts) > 1 else signal_parts[0]
    labels = np.concatenate(label_parts, axis=0) if len(label_parts) > 1 else label_parts[0]
    if model_name == "anyppg":
        if sigs.ndim != 3 or sigs.shape[1] != 1 or not sigs.shape[-1]:
            raise ValueError("Expected PPG arrays with shape (N, L) or (N, 1, L)")
        if labels.ndim != 1:
            raise ValueError("Expected one label per segment")
        if not np.isfinite(sigs).all() or not np.isfinite(labels).all():
            raise ValueError(f"Non-finite signals or labels in the {split} split")

    target_len = int(target_sr * target_duration)
    current_len = sigs.shape[-1]
    
    if current_len != target_len:
        if progress_bar: progress_bar.write(f"  -> Resampling: {current_len} -> {target_len} (SR: {target_sr}, Dur: {target_duration}s)")
        sigs = resample(sigs, target_len, axis=-1)
    
    tensor_x = torch.from_numpy(sigs).float()
    tensor_y = torch.from_numpy(labels).float()
    
    if tensor_y.ndim == 1:
        tensor_y = tensor_y.unsqueeze(1)

    dataset = TensorDataset(tensor_x, tensor_y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    if model_name != 'chronos-2' and model_name != 'chronos-2-synth' and model_name != 'chronos-2-small':
        model.to(device)
        model.eval()
    else:
        model.pipeline.model.eval()
    embeds_all = []
    labels_all = []
    
    
    with torch.no_grad():
        desc = f"Extracting {split}"
        iterator = tqdm(loader, desc=desc, leave=False) if not progress_bar else loader
        
        for x, y in iterator:
            x = x.to(device)
            if model_name == "anyppg":
                mean = x.mean(dim=-1, keepdim=True)
                std = x.std(dim=-1, correction=0, keepdim=True)
                x = (x - mean) / std.clamp_min(1e-8)
            if model_name != 'chronos-2' and model_name != 'chronos-2-synth' and model_name != 'chronos-2-small' and model_name != 'moment':
                out = model(x)
            elif model_name == 'chronos-2' or model_name == 'chronos-2-synth' or model_name == 'chronos-2-small':
                out = model(x.to('cpu'))
            else:
                out = model(x_enc=x).embeddings
            if out.ndim == 3:
                out = out.mean(dim=1)
            embeds_all.append(out.cpu().numpy())
            labels_all.append(y.numpy())
            
            if progress_bar:
                progress_bar.update(len(x))

    final_embeds = np.concatenate(embeds_all, axis=0)
    final_labels = np.concatenate(labels_all, axis=0)

    # 4. 保存
    save_path = save_dir / f'{split}_embeds.npz'
    save_dir.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, embeds=final_embeds, labels=final_labels)
    if progress_bar: progress_bar.write(f"Saved to {save_path}")


def process_single_task_on_gpu(
    gpu_id: int, 
    model_cfg: Dict, 
    ds_cfg: Dict, 
    task_cfg: Dict, 
    batch_size: int, 
    num_workers: int, 
    save_root: str
):
    return process_single_task(
        device=torch.device(f"cuda:{gpu_id}"),
        model_cfg=model_cfg,
        ds_cfg=ds_cfg,
        task_cfg=task_cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        save_root=save_root,
    )


def process_single_task(
    device: torch.device,
    model_cfg: Dict,
    ds_cfg: Dict,
    task_cfg: Dict,
    batch_size: int,
    num_workers: int,
    save_root: str | Path,
) -> Path:
    model_name = model_cfg['name']
    ckpt_path = model_cfg['ckpt']
    model_sr = model_cfg.get('sr', 125)
    model_dur = model_cfg.get('duration', 10)
    
    ds_root = Path(ds_cfg['root'])
    ds_name = ds_root.stem
    task_name = task_cfg['name']
    
    model = get_model(model_name, ckpt_path, device)
    if "chronos" not in model_name:
        model.to(device)
    save_dir = Path(save_root) / model_name / ds_name / task_name

    for split in ("train", "test"):
        extract_split_embeddings(
            model_name=model_name,
            model=model,
            dataset_dir=ds_root,
            data_name=task_name,
            split=split,
            signal_key=task_cfg['signal'],
            label_key=task_cfg['label'],
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            save_dir=save_dir,
            target_sr=model_sr,
            target_duration=model_dur,
        )
    return save_dir


def main():
    mp.set_start_method('spawn', force=True) 

    models = [
        {'name': 'clip', 'ckpt': './eval_models/clip/ckpt.example.pt', 'sr': 125, 'duration': 10}, 
    ]

    data_root_base = './preprocessed_datasets'
    
    datasets = [
        {
            'root': f'{data_root_base}/butppg',
            'tasks': [
                {'name': 'DBPData', 'signal': 'PPG', 'label': 'DBP'},
                {'name': 'HRData',  'signal': 'PPG', 'label': 'HR'},
                {'name': 'SBPData', 'signal': 'PPG', 'label': 'SBP'},
                {'name': 'SQIData', 'signal': 'PPG', 'label': 'Quality'},
            ]
        },
        {
            'root': f'{data_root_base}/dalia',
            'tasks': [{'name': 'HRData', 'signal': 'PPG', 'label': 'HR'}]
        },
        {
            'root': f'{data_root_base}/gyroppgacc',
            'tasks': [{'name': 'HRData', 'signal': 'PPG', 'label': 'HR'}]
        },
        {
            'root': f'{data_root_base}/ucibp',
            'tasks': [
                {'name': 'DBPData', 'signal': 'PPG', 'label': 'DBP'},
                {'name': 'SBPData', 'signal': 'PPG', 'label': 'SBP'},
            ]
        },
        {
            'root': f'{data_root_base}/wesad',
            'tasks': [
                {'name': 'EmotionData', 'signal': 'PPG', 'label': 'Emotion'},
                {'name': 'StressData', 'signal': 'PPG', 'label': 'Stress'},
            ]
        },
        {
            'root': f'{data_root_base}/deepbeat',
            'tasks': [
                {'name': 'AFData', 'signal': 'PPG', 'label': 'AF'},
            ]           
        }
    ]

    BATCH_SIZE = 2056
    NUM_WORKERS_PER_LOADER = 8
    SAVE_ROOT = './eval_embeddings'
    
    AVAILABLE_GPUS = [2, 3, 4, 5, 6, 7]

    print(f"Available GPUs: {AVAILABLE_GPUS}")
    
    task_queue = []
    for model_cfg in models:
        for ds_cfg in datasets:
            for task_cfg in ds_cfg['tasks']:
                task_queue.append({
                    'model': model_cfg,
                    'ds': ds_cfg,
                    'task': task_cfg
                })
    
    print(f"Total tasks: {len(task_queue)}")
    
    with ProcessPoolExecutor(max_workers=len(AVAILABLE_GPUS)) as executor:
        futures = []
        for i, job in enumerate(task_queue):
            gpu_id = AVAILABLE_GPUS[i % len(AVAILABLE_GPUS)]
            
            f = executor.submit(
                process_single_task_on_gpu,
                gpu_id,
                job['model'],
                job['ds'],
                job['task'],
                BATCH_SIZE,
                NUM_WORKERS_PER_LOADER,
                SAVE_ROOT
            )
            futures.append(f)
        
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Overall Progress"):
            pass
        
        for f in futures:
            f.result()

if __name__ == '__main__':
    main()
