"""
SatQuery - Dataset Verification & Statistics
=============================================
Validates downloaded datasets and generates a summary report.

Usage:
    python verify_datasets.py
    python verify_datasets.py --category classification
"""

import argparse
import os
import json
from pathlib import Path
from collections import defaultdict


def count_files(directory, extensions=None):
    """Count files in a directory, optionally filtering by extension."""
    if not os.path.exists(directory):
        return 0, 0  # count, size_bytes

    total_count = 0
    total_size = 0
    for root, dirs, files in os.walk(directory):
        for f in files:
            if extensions is None or any(f.lower().endswith(ext) for ext in extensions):
                total_count += 1
                total_size += os.path.getsize(os.path.join(root, f))
    return total_count, total_size


def format_size(size_bytes):
    """Format bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy"}
LABEL_EXTS = {".json", ".csv", ".txt", ".geojson", ".xml"}


EXPECTED_DATASETS = {
    # VQA
    "data/vqa/rsvqa_lr": {"name": "RSVQA-LR", "category": "vqa"},
    "data/vqa/rsvqa_hr": {"name": "RSVQA-HR", "category": "vqa"},
    "data/vqa/rsvqaxben": {"name": "RSVQAxBEN", "category": "vqa"},
    # Captioning
    "data/captioning/rsicd": {"name": "RSICD", "category": "captioning"},
    "data/captioning/ucm_captions": {"name": "UCM-Captions", "category": "captioning"},
    "data/captioning/sydney_captions": {"name": "Sydney-Captions", "category": "captioning"},
    # Classification
    "data/classification/eurosat": {"name": "EuroSAT", "category": "classification"},
    "data/classification/ucmerced": {"name": "UC Merced", "category": "classification"},
    "data/classification/aid": {"name": "AID", "category": "classification"},
    "data/classification/patternnet": {"name": "PatternNet", "category": "classification"},
    # Change Detection
    "data/change_detection/levir_cd": {"name": "LEVIR-CD", "category": "change_detection"},
    "data/change_detection/whu_cd": {"name": "WHU-CD", "category": "change_detection"},
    # Segmentation
    "data/segmentation/vaihingen": {"name": "ISPRS Vaihingen", "category": "segmentation"},
    "data/segmentation/potsdam": {"name": "ISPRS Potsdam", "category": "segmentation"},
    # Sentinel-2
    "data/sentinel2/india": {"name": "Sentinel-2 (India)", "category": "sentinel2"},
}


def verify_datasets(base_dir=None, category_filter=None):
    """Verify all expected datasets and print a summary."""
    if base_dir is None:
        base_dir = str(Path(__file__).resolve().parent.parent.parent)

    print("\n" + "=" * 85)
    print("  SatQuery Dataset Verification Report")
    print(f"  Base: {base_dir}")
    print("=" * 85)

    stats_by_category = defaultdict(lambda: {"present": 0, "missing": 0, "total_files": 0, "total_size": 0})
    all_results = []

    for rel_path, info in EXPECTED_DATASETS.items():
        cat = info["category"]
        if category_filter and cat not in category_filter:
            continue

        abs_path = os.path.join(base_dir, rel_path)
        exists = os.path.exists(abs_path)

        if exists:
            img_count, img_size = count_files(abs_path, IMAGE_EXTS)
            label_count, label_size = count_files(abs_path, LABEL_EXTS)
            total_count, total_size = count_files(abs_path)
            status = "✅"
            stats_by_category[cat]["present"] += 1
            stats_by_category[cat]["total_files"] += total_count
            stats_by_category[cat]["total_size"] += total_size
        else:
            img_count = img_size = label_count = label_size = total_count = total_size = 0
            status = "❌"
            stats_by_category[cat]["missing"] += 1

        result = {
            "name": info["name"],
            "category": cat,
            "path": rel_path,
            "exists": exists,
            "image_files": img_count,
            "label_files": label_count,
            "total_files": total_count,
            "total_size": total_size,
        }
        all_results.append(result)

        print(
            f"\n  {status} {info['name']:<25} [{cat}]"
        )
        if exists:
            print(f"     📁 {total_count} files ({format_size(total_size)})")
            print(f"     🖼️  {img_count} images | 🏷️  {label_count} label files")
        else:
            print(f"     Path not found: {rel_path}")

    # Category summary
    print(f"\n{'=' * 85}")
    print("  CATEGORY SUMMARY")
    print(f"{'=' * 85}")
    print(f"  {'Category':<20} {'Present':<10} {'Missing':<10} {'Files':<12} {'Size':<12}")
    print(f"  {'─' * 64}")

    total_present = 0
    total_missing = 0
    grand_total_files = 0
    grand_total_size = 0

    for cat in ["vqa", "captioning", "classification", "change_detection", "segmentation", "sentinel2"]:
        if category_filter and cat not in category_filter:
            continue
        s = stats_by_category[cat]
        print(
            f"  {cat:<20} {s['present']:<10} {s['missing']:<10} "
            f"{s['total_files']:<12} {format_size(s['total_size']):<12}"
        )
        total_present += s["present"]
        total_missing += s["missing"]
        grand_total_files += s["total_files"]
        grand_total_size += s["total_size"]

    print(f"  {'─' * 64}")
    print(
        f"  {'TOTAL':<20} {total_present:<10} {total_missing:<10} "
        f"{grand_total_files:<12} {format_size(grand_total_size):<12}"
    )
    print(f"{'=' * 85}\n")

    # Save report
    report_path = os.path.join(base_dir, "data", "verification_report.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(
            {
                "total_present": total_present,
                "total_missing": total_missing,
                "total_files": grand_total_files,
                "total_size_bytes": grand_total_size,
                "datasets": all_results,
            },
            f,
            indent=2,
        )
    print(f"  Report saved to: {report_path}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Verify SatQuery datasets")
    parser.add_argument(
        "--category",
        nargs="+",
        choices=["vqa", "captioning", "classification", "change_detection", "segmentation", "sentinel2"],
        help="Only verify specific categories",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base project directory",
    )
    args = parser.parse_args()
    verify_datasets(base_dir=args.base_dir, category_filter=args.category)


if __name__ == "__main__":
    main()
