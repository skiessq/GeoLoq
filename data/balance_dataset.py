"""Balance country and Portuguese city image counts by random undersampling.

Caps each country directory (excluding PT subfolders) to ``--max-per-country``
and each city directory under ``PT/`` to ``--max-per-city`` images.
"""

import argparse
import random
from pathlib import Path

MAX_IMAGES_PER_COUNTRY = 2000
MAX_IMAGES_PER_CITY_PT = 300


def get_image_files(directory: Path) -> list[Path]:
    """Return sorted JPG files directly inside ``directory``."""
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"
    )


def cap_directory(
    directory: Path,
    max_images: int,
    rng: random.Random,
    dry_run: bool = False,
) -> int:
    """Randomly remove excess images in ``directory`` so at most ``max_images`` remain."""
    images = get_image_files(directory)
    total = len(images)
    if total <= max_images:
        return 0

    excess = total - max_images
    to_remove = rng.sample(images, excess)
    for img_path in to_remove:
        if not dry_run:
            img_path.unlink()

    action = "Would remove" if dry_run else "Removed"
    print(f"  {action} {excess:,} images from {directory} (kept {max_images:,}/{total:,})")
    return excess


def balance_dataset(
    dataset_path: Path,
    max_per_country: int,
    max_per_city: int,
    seed: int = 42,
    dry_run: bool = False,
) -> None:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    rng = random.Random(seed)
    total_removed = 0

    for country_dir in sorted(d for d in dataset_path.iterdir() if d.is_dir()):
        if country_dir.name == "PT":
            for city_dir in sorted(d for d in country_dir.iterdir() if d.is_dir()):
                total_removed += cap_directory(city_dir, max_per_city, rng, dry_run=dry_run)
        else:
            total_removed += cap_directory(country_dir, max_per_country, rng, dry_run=dry_run)

    summary = "Would remove" if dry_run else "Removed"
    print(f"{summary} {total_removed:,} excess images in total (seed={seed}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Balance GeoLoq country and Portuguese city folders by random undersampling."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Root dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--max-per-country",
        type=int,
        default=MAX_IMAGES_PER_COUNTRY,
        help=f"Maximum images per country folder (default: {MAX_IMAGES_PER_COUNTRY}).",
    )
    parser.add_argument(
        "--max-per-city",
        type=int,
        default=MAX_IMAGES_PER_CITY_PT,
        help=f"Maximum images per Portuguese city folder (default: {MAX_IMAGES_PER_CITY_PT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview how many images would be removed without deleting files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    balance_dataset(
        dataset_path=args.dataset_dir,
        max_per_country=args.max_per_country,
        max_per_city=args.max_per_city,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
