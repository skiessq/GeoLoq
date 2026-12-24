"""Organize raw OpenStreetView-5M shards into country and Portuguese city folders.

Expected raw layout:
    dataset/
        train.csv
        00/*.jpg
        01/*.jpg
        ...

Output layout:
    dataset/
        AR/*.jpg
        AU/*.jpg
        ...
        PT/
            Braga/*.jpg
            Coimbra/*.jpg
            ...
"""

import argparse
import csv
import shutil
from pathlib import Path

COUNTRIES_SELECTED = {
    "AR", "AU", "BR", "CA", "DE",
    "ES", "FR", "GB", "GR", "IT",
    "JP", "MX", "NL", "PL", "SE",
    "NO", "ZA", "US", "PT",
}

CITIES_SELECTED_PT = {
    "Braga", "Coimbra", "Faro", "Grandola",
    "Lisbon", "Porto", "Setubal", "Vila Real",
}

DEFAULT_SOURCE_SUBDIRS = ["00", "01", "02", "03", "04"]


def load_metadata(csv_path: Path) -> dict[str, tuple[str, str | None]]:
    """Read train.csv and keep only the target countries and Portuguese cities."""
    records: dict[str, tuple[str, str | None]] = {}
    with csv_path.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            country = row.get("country", "").strip()
            if country not in COUNTRIES_SELECTED:
                continue

            img_id = row.get("id", "").strip()
            if country == "PT":
                city = row.get("city", "").strip()
                if city not in CITIES_SELECTED_PT:
                    continue
            else:
                city = None

            records[img_id] = (country, city)

    return records


def organize_dataset(
    base_dir: Path,
    csv_path: Path,
    source_subdirs: list[str],
    cleanup: bool = False,
) -> None:
    """Move matching images into class directories and optionally delete raw shards."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")

    records = load_metadata(csv_path)
    print(f"Loaded {len(records):,} target records from {csv_path}")

    moved_count = 0
    for subdir_name in source_subdirs:
        subdir_path = base_dir / subdir_name
        if not subdir_path.exists():
            continue

        for item in sorted(subdir_path.iterdir()):
            if not item.is_file() or item.suffix.lower() == ".csv":
                continue

            match = records.get(item.stem)
            if match is None:
                continue

            country, city = match
            dest_folder = (base_dir / "PT" / city) if country == "PT" else (base_dir / country)
            dest_folder.mkdir(parents=True, exist_ok=True)

            dest_file = dest_folder / item.name
            shutil.move(str(item), str(dest_file))
            moved_count += 1

    print(f"Moved {moved_count:,} images into class directories under {base_dir}")

    if not cleanup:
        print("Raw shard directories left intact (pass --cleanup to remove unused files).")
        return

    removed_count = 0
    for subdir_name in source_subdirs:
        subdir_path = base_dir / subdir_name
        if not subdir_path.exists():
            continue

        for item in subdir_path.rglob("*"):
            if item.is_file() and item.suffix.lower() != ".csv":
                item.unlink()
                removed_count += 1

        for dirpath in sorted(subdir_path.rglob("*"), reverse=True):
            if dirpath.is_dir():
                try:
                    dirpath.rmdir()
                except OSError:
                    pass

        try:
            subdir_path.rmdir()
        except OSError:
            pass

    print(f"Cleanup complete: removed {removed_count:,} unused files from shard directories.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Curate OpenStreetView-5M shards into country and Portuguese city folders."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Root dataset directory containing raw shards (default: dataset).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Path to train.csv (default: <dataset-dir>/train.csv).",
    )
    parser.add_argument(
        "--shards",
        nargs="+",
        default=DEFAULT_SOURCE_SUBDIRS,
        help="Raw shard subdirectory names to scan (default: 00 01 02 03 04).",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete unused image files and empty raw shard directories after moving.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path or (args.dataset_dir / "train.csv")
    organize_dataset(
        base_dir=args.dataset_dir,
        csv_path=csv_path,
        source_subdirs=args.shards,
        cleanup=args.cleanup,
    )


if __name__ == "__main__":
    main()
