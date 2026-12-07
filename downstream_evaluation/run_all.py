import argparse
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

if __package__:
    from .extract_emb import process_single_task
    from .linear_prob import run_linear_probe_solver
else:
    from extract_emb import process_single_task
    from linear_prob import run_linear_probe_solver


MODULE_DIR = Path(__file__).resolve().parent
DATASETS = {
    "realworldppg": {
        "IdentifyData": ("ID", "classification"),
    },
    "butppg": {
        "DBPData": ("DBP", "regression"),
        "HRData": ("HR", "regression"),
        "SBPData": ("SBP", "regression"),
        "SQIData": ("Quality", "classification"),
    },
    "dalia": {
        "HRData": ("HR", "regression"),
    },
    "gyro_acc": {
        "HRData": ("HR", "regression"),
    },
    "ucibp": {
        "DBPData": ("DBP", "regression"),
        "SBPData": ("SBP", "regression"),
    },
    "weasd": {
        "EmotionData": ("Emotion", "classification"),
        "StressData": ("Stress", "classification"),
    },
    "deepbeat": {
        "AFData": ("AF", "classification"),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the pretrained AnyPPG PPG encoder.")
    parser.add_argument("--data-root", type=Path, default=MODULE_DIR / "preprocessed_datasets")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--task", help="Task name within the selected dataset")
    parser.add_argument("--checkpoint", type=Path, help="Path to an AnyPPG PPG encoder state dict")
    parser.add_argument("--device", default="cuda:0", help="Device for feature extraction (defaults to cuda:0)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0, help="Number of data-loader workers")
    parser.add_argument("--duration", type=int, default=10, help="Duration of each input segment in seconds")
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.task):
        parser.error("--dataset and --task must be supplied together")
    if args.dataset and args.task not in DATASETS[args.dataset]:
        parser.error(f"Unknown task for {args.dataset}: {args.task}. Choose from {', '.join(DATASETS[args.dataset])}.")
    if args.batch_size < 1 or args.workers < 0 or args.duration < 1:
        parser.error("--batch-size and --duration must be positive and --workers must be nonnegative")
    return args


def evaluate_task(args, device, dataset, task, label, task_type):
    destination = args.output_dir / "eval_embeddings" / "anyppg" / dataset / task
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{task}-") as staging:
        stage_root = Path(staging)
        embedding_dir = process_single_task(
            device=device,
            model_cfg={"name": "anyppg", "ckpt": args.checkpoint, "sr": 125, "duration": args.duration},
            ds_cfg={"root": args.data_root / dataset},
            task_cfg={"name": task, "signal": "PPG", "label": label},
            batch_size=args.batch_size,
            num_workers=args.workers,
            save_root=stage_root,
        )
        metrics, predictions = run_linear_probe_solver(embedding_dir, task_type, n_jobs=1)
        output = embedding_dir / "eval_outputs"
        output.mkdir()
        np.savez(
            output / "predictions.npz",
            y_true=predictions["y_true"],
            y_pred=predictions["y_pred"],
            y_prob=predictions["y_prob"] if predictions["y_prob"] is not None else np.empty(0),
        )

        if not destination.exists():
            embedding_dir.rename(destination)
        else:
            artifacts = ("train_embeds.npz", "test_embeds.npz", "eval_outputs/predictions.npz")
            with ExitStack() as rollback:
                for artifact in artifacts:
                    target = destination / artifact
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.is_dir() and not target.is_symlink():
                        raise IsADirectoryError(f"Expected an output file at {target}")
                    if target.exists() or target.is_symlink():
                        previous = stage_root / "previous" / artifact
                        previous.parent.mkdir(parents=True, exist_ok=True)
                        target.rename(previous)
                        rollback.callback(previous.replace, target)
                    else:
                        rollback.callback(target.unlink, missing_ok=True)
                    (embedding_dir / artifact).replace(target)
                rollback.pop_all()

    return {"Model": "anyppg", "Dataset": dataset, "Task_Type": task_type, **metrics}


def save_results(results, workbook):
    workbook.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=workbook.parent, suffix=".xlsx", delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        writer_options = {}
        if workbook.exists():
            copyfile(workbook, temp_path)
            writer_options = {"mode": "a", "if_sheet_exists": "replace"}
        with pd.ExcelWriter(temp_path, engine="openpyxl", **writer_options) as writer:
            for sheet, row in results.items():
                pd.DataFrame([row]).to_excel(writer, sheet_name=sheet, index=False)
        temp_path.replace(workbook)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.dataset:
        datasets = {args.dataset: {args.task: DATASETS[args.dataset][args.task]}}
    else:
        datasets = DATASETS

    results = {}
    failed = []
    for dataset, tasks in datasets.items():
        for task, (label, task_type) in tasks.items():
            sheet = f"{dataset}_{task}"
            try:
                results[sheet] = evaluate_task(args, device, dataset, task, label, task_type)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                failed.append(sheet)
                tqdm.write(f"[Failed] {dataset}/{task}: {exc}")

    if results:
        workbook = args.output_dir / "results" / "LP_Result.xlsx"
        save_results(results, workbook)
        print(f"Results written to {workbook}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
