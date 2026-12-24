"""Hyperparameter optimization using exhaustive Grid Search.

Evaluates every combination of learning rate and dropout over the specified grids
and optionally retrains the winning configuration for ``--final-epochs``.
"""

import argparse
import copy
import importlib
import itertools
from pathlib import Path
import sys

import torch


def _import_model_module(module_name: str):
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module(module_name)


def optimize(train_function, data, lr_grid: list[float], dropout_grid: list[float], epochs: int = 6):
    best_score = -1.0
    best_params = None
    best_model_state = None

    combinations = list(itertools.product(lr_grid, dropout_grid))
    total = len(combinations)

    for idx, (learning_rate, dropout) in enumerate(combinations, 1):
        print(
            f"\n[Grid {idx}/{total}] LR={learning_rate:.6f} | Dropout={dropout:.4f}",
            flush=True,
        )
        model, f1 = train_function(
            learning_rate=learning_rate,
            dropout=dropout,
            epochs=epochs,
            data=data,
            verbose=True,
        )
        print(f"--> Validation macro F1: {f1:.4f}", flush=True)

        if f1 > best_score:
            best_score = f1
            best_params = (learning_rate, dropout)
            best_model_state = copy.deepcopy(model.state_dict())

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Total evaluations: {total}")
    print(f"Total optimization epochs: {total * epochs}")
    return best_params, best_score, best_model_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize learning rate and dropout with exhaustive Grid Search."
    )
    parser.add_argument(
        "--model",
        default="train_countries",
        help="Training module name (e.g., train_countries or train_cities).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Path to the curated dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for checkpoints, confusion matrices, and Grad-CAM images (default: outputs).",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Optional filename prefix tag (e.g., 'cities_' -> resnet101_cities_grid_100pct).",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[1.00],
        help="Training-set fractions to optimize (default: 1.0).",
    )
    parser.add_argument(
        "--lrs",
        type=float,
        nargs="+",
        default=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 3e-3],
        help="Grid of learning rates to evaluate.",
    )
    parser.add_argument(
        "--dropouts",
        type=float,
        nargs="+",
        default=[0.10, 0.25, 0.35, 0.50],
        help="Grid of dropout values to evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    module = _import_model_module(args.model)
    base_data = module.prepare_base_data(dataset_dir=args.dataset_dir)
    summary = []

    for frac in args.fractions:
        pct = int(round(frac * 100))
        prefix = f"resnet101_{args.tag}grid_{pct}pct"
        print(f"\n{'=' * 60}\nGRID SEARCH OPTIMIZATION | TRAIN = {pct}%\n{'=' * 60}")

        data = module.get_data_for_fraction(base_data, train_frac=frac)
        params, score, best_state = optimize(
            module.train_model, data, args.lrs, args.dropouts, epochs=args.epochs
        )
        print(
            f"\n[{pct}%] Best LR: {params[0]:.8f} | Best Dropout: {params[1]:.4f} | "
            f"Search Val F1: {score:.4f}"
        )

        if args.final_epochs > args.epochs:
            print(f"Retraining final model ({pct}%) for {args.final_epochs} epochs...")
            model, val_f1 = module.train_model(
                learning_rate=params[0],
                dropout=params[1],
                epochs=args.final_epochs,
                data=data,
                verbose=True,
            )
        else:
            model = module.MODEL_CLASS(num_classes=len(data[0]), dropout=params[1]).to(
                module.DEVICE
            )
            model.load_state_dict(best_state)
            val_f1 = score

        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": data[0],
                "train_fraction": frac,
                "learning_rate": params[0],
                "dropout": params[1],
            },
            args.output_dir / f"{prefix}.pth",
        )
        test_f1 = module.evaluate_test(model, data, prefix=prefix, output_dir=args.output_dir)
        summary.append((pct, params[0], params[1], val_f1, test_f1))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 60}\nGRID SEARCH FINAL SUMMARY (RESNET-101)\n{'=' * 60}")
    for pct, lr, do, val_f1, test_f1 in summary:
        print(
            f"Train {pct:3d}% | LR={lr:.6f} | Dropout={do:.4f} -> "
            f"Val macro F1: {val_f1:.4f} | Test macro F1: {test_f1:.4f}"
        )
