"""Hyperparameter optimization using Particle Swarm Optimization (PSO).

Searches learning rate (log-scaled in [1e-5, 10^-2.5]) and dropout ([0.10, 0.60])
using ``SwarmPackagePy.pso``, caching repeated evaluations and optionally
retraining the best configuration for ``--final-epochs``.
"""

import argparse
import copy
import importlib
from pathlib import Path
import sys

import numpy as np
import SwarmPackagePy
import torch


def _import_model_module(module_name: str):
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module(module_name)


def optimize(train_function, data, epochs: int = 6, particles: int = 3, iterations: int = 2):
    best_score = -1.0
    best_params = None
    best_model_state = None
    cache: dict[tuple[float, float], float] = {}

    def objective(x):
        nonlocal best_score, best_params, best_model_state
        learning_rate = 10 ** float(x[0])
        dropout = float(x[1])
        key = (round(learning_rate, 6), round(dropout, 4))

        if key not in cache:
            print(f"\n[PSO] LR={learning_rate:.6f} | Dropout={dropout:.4f}", flush=True)
            model, f1 = train_function(
                learning_rate=learning_rate,
                dropout=dropout,
                epochs=epochs,
                data=data,
                verbose=True,
            )
            cache[key] = f1
            print(f"--> Validation macro F1: {f1:.4f}", flush=True)

            if f1 > best_score:
                best_score = f1
                best_params = (learning_rate, dropout)
                best_model_state = copy.deepcopy(model.state_dict())

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return 1.0 - cache[key]

    SwarmPackagePy.pso(
        n=particles,
        function=objective,
        lb=np.array([-5.0, 0.10]),
        ub=np.array([-2.5, 0.60]),
        dimension=2,
        iteration=iterations,
    )
    print(f"Unique evaluations: {len(cache)}")
    print(f"Total optimization epochs: {len(cache) * epochs}")
    return best_params, best_score, best_model_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize learning rate and dropout with Particle Swarm Optimization (PSO)."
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
        help="Optional filename prefix tag (e.g., 'cities_' -> resnet101_cities_pso_100pct).",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[1.00],
        help="Training-set fractions to optimize (default: 1.0).",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=20)
    parser.add_argument("--particles", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    module = _import_model_module(args.model)
    base_data = module.prepare_base_data(dataset_dir=args.dataset_dir)
    summary = []

    for frac in args.fractions:
        pct = int(round(frac * 100))
        prefix = f"resnet101_{args.tag}pso_{pct}pct"
        print(f"\n{'=' * 60}\nPSO OPTIMIZATION | TRAIN = {pct}%\n{'=' * 60}")

        data = module.get_data_for_fraction(base_data, train_frac=frac)
        params, score, best_state = optimize(
            module.train_model, data, args.epochs, args.particles, args.iterations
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

    print(f"\n{'=' * 60}\nPSO FINAL SUMMARY (RESNET-101)\n{'=' * 60}")
    for pct, lr, do, val_f1, test_f1 in summary:
        print(
            f"Train {pct:3d}% | LR={lr:.6f} | Dropout={do:.4f} -> "
            f"Val macro F1: {val_f1:.4f} | Test macro F1: {test_f1:.4f}"
        )
