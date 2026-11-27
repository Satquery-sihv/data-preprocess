"""
SatQuery Dataset Downloader - Main Entry Point
================================================
Downloads all datasets required for the SatQuery pipeline:
  1. VQA datasets (RSVQA-LR, RSVQA-HR, RSVQAxBEN)
  2. Captioning datasets (RSICD, UCM-Captions, Sydney-Captions)
  3. Classification datasets (EuroSAT, BigEarthNet, UC Merced, AID, PatternNet)
  4. Change Detection datasets (LEVIR-CD, WHU-CD)
  5. Segmentation datasets (ISPRS Vaihingen, ISPRS Potsdam)
  6. Raw Sentinel-2 imagery via Google Earth Engine

Usage:
    python download_all.py                  # Download everything
    python download_all.py --category vqa   # Download only VQA datasets
    python download_all.py --list           # List all available datasets
"""

import argparse
import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Dataset Registry
# ---------------------------------------------------------------------------
DATASET_REGISTRY = {
    # ── VQA Datasets ──────────────────────────────────────────────────────
    "rsvqa_lr": {
        "category": "vqa",
        "name": "RSVQA Low Resolution",
        "description": "Remote sensing VQA dataset based on Sentinel-2 (low resolution 256x256 images)",
        "source": "https://rsvqa.sylvainlobry.com/",
        "size_approx": "~1.2 GB",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/RSVQA-LR",
        "destination": "data/vqa/rsvqa_lr",
        "citation": "Lobry et al., 'RSVQA: Visual Question Answering for Remote Sensing Data', TGRS 2020",
    },
    "rsvqa_hr": {
        "category": "vqa",
        "name": "RSVQA High Resolution",
        "description": "Remote sensing VQA dataset with high resolution aerial images (512x512)",
        "source": "https://rsvqa.sylvainlobry.com/",
        "size_approx": "~14 GB",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/RSVQA-HR",
        "destination": "data/vqa/rsvqa_hr",
        "citation": "Lobry et al., 'RSVQA: Visual Question Answering for Remote Sensing Data', TGRS 2020",
    },
    "rsvqaxben": {
        "category": "vqa",
        "name": "RSVQAxBEN",
        "description": "Large-scale RS-VQA built on BigEarthNet (Sentinel-2), ~15M QA pairs",
        "source": "https://rsvqa.sylvainlobry.com/",
        "size_approx": "~60 GB (images) + ~2 GB (QA pairs)",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/RSVQAxBEN",
        "destination": "data/vqa/rsvqaxben",
        "citation": "Lobry et al., 'RSVQA Meets BigEarthNet', JSTARS 2021",
    },

    # ── Captioning Datasets ───────────────────────────────────────────────
    "rsicd": {
        "category": "captioning",
        "name": "RSICD (Remote Sensing Image Captioning Dataset)",
        "description": "10,921 RS images with 5 captions each, 30 scene classes",
        "source": "https://github.com/201528014227051/RSICD_optimal",
        "size_approx": "~600 MB",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/RSICD-captions",
        "destination": "data/captioning/rsicd",
        "citation": "Lu et al., 'Exploring Models and Data for Remote Sensing Image Caption Generation', TGRS 2018",
    },
    "ucm_captions": {
        "category": "captioning",
        "name": "UCM-Captions",
        "description": "2,100 aerial images (256x256) from UC Merced with 5 captions each",
        "source": "https://github.com/201528014227051/RSICD_optimal",
        "size_approx": "~320 MB",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/UCM-Captions",
        "destination": "data/captioning/ucm_captions",
        "citation": "Qu et al., 'Deep Semantic Understanding of High Resolution RS Image', CITS 2016",
    },
    "sydney_captions": {
        "category": "captioning",
        "name": "Sydney-Captions",
        "description": "613 aerial images (500x500) of Sydney with 5 captions each",
        "source": "https://huggingface.co/datasets/isaaccorley/Sydney-Captions",
        "size_approx": "~160 MB",
        "download_method": "huggingface",
        "hf_repo": "isaaccorley/Sydney-Captions",
        "destination": "data/captioning/sydney_captions",
        "citation": "Qu et al., 'Deep Semantic Understanding of High Resolution RS Image', CITS 2016",
    },

    # ── Classification Datasets ───────────────────────────────────────────
    "eurosat": {
        "category": "classification",
        "name": "EuroSAT",
        "description": "27,000 Sentinel-2 image patches (64x64), 10 LULC classes, 13 bands",
        "source": "https://zenodo.org/records/7711810",
        "size_approx": "~2.8 GB (MS) / ~90 MB (RGB)",
        "download_method": "direct",
        "urls": [
            "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
            "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip",
        ],
        "destination": "data/classification/eurosat",
        "citation": "Helber et al., 'EuroSAT: A Novel Dataset and DNN Benchmark for LULC Classification', JSTARS 2019",
    },
    "ucmerced": {
        "category": "classification",
        "name": "UC Merced Land Use",
        "description": "2,100 aerial images (256x256), 21 land-use classes, 100 images/class",
        "source": "http://weegee.vision.ucmerced.edu/datasets/landuse.html",
        "size_approx": "~317 MB",
        "download_method": "direct",
        "urls": [
            "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip"
        ],
        "destination": "data/classification/ucmerced",
        "citation": "Yang & Newsam, 'Bag-of-Visual-Words for Geographic Scene Classification', ACM SIGSPATIAL 2010",
    },
    "aid": {
        "category": "classification",
        "name": "AID (Aerial Image Dataset)",
        "description": "10,000 aerial images (600x600), 30 scene classes from Google Earth",
        "source": "https://captain-whu.github.io/AID/",
        "size_approx": "~2.4 GB",
        "download_method": "huggingface",
        "hf_repo": "blanchon/AID",
        "destination": "data/classification/aid",
        "citation": "Xia et al., 'AID: A Benchmark Dataset for Performance Evaluation of Aerial Scene Classification', TGRS 2017",
    },
    "patternnet": {
        "category": "classification",
        "name": "PatternNet",
        "description": "30,400 images (256x256), 38 scene classes for retrieval & classification",
        "source": "https://sites.google.com/view/zhouwx/dataset",
        "size_approx": "~1.4 GB",
        "download_method": "huggingface",
        "hf_repo": "jonathan-roberts1/PatternNet",
        "destination": "data/classification/patternnet",
        "citation": "Zhou et al., 'PatternNet: A Benchmark Dataset for Performance Evaluation of RSIR', ISPRS 2018",
    },

    # ── Change Detection Datasets ─────────────────────────────────────────
    "levir_cd": {
        "category": "change_detection",
        "name": "LEVIR-CD",
        "description": "637 bi-temporal image pairs (1024x1024) for building change detection",
        "source": "https://levir.buaa.edu.cn/Datasets.htm",
        "size_approx": "~2.5 GB",
        "download_method": "gdown",
        "gdrive_id": "1RUDY3bAHCXEqhDzJRNtcL78xMhVtyFGJ",
        "destination": "data/change_detection/levir_cd",
        "citation": "Chen & Shi, 'A Spatial-Temporal Attention-Based Method for RSCD', RS 2020",
    },
    "whu_cd": {
        "category": "change_detection",
        "name": "WHU Building Change Detection",
        "description": "Bi-temporal aerial images (0.075m) for building change detection in Christchurch",
        "source": "https://gpcv.whu.edu.cn/data/building_dataset.html",
        "size_approx": "~3.2 GB",
        "download_method": "manual",
        "manual_url": "https://gpcv.whu.edu.cn/data/building_dataset.html",
        "destination": "data/change_detection/whu_cd",
        "citation": "Ji et al., 'Fully Convolutional Networks for Multi-Source Building Extraction', TGRS 2019",
    },

    # ── Segmentation Datasets ─────────────────────────────────────────────
    "vaihingen": {
        "category": "segmentation",
        "name": "ISPRS Vaihingen",
        "description": "33 aerial image patches, 6 classes, 9 cm GSD, semantic labeling benchmark",
        "source": "https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx",
        "size_approx": "~1.8 GB",
        "download_method": "manual",
        "manual_url": "https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-vaihingen.aspx",
        "destination": "data/segmentation/vaihingen",
        "citation": "ISPRS WG II/4 Benchmark, Vaihingen 2D Semantic Labeling",
    },
    "potsdam": {
        "category": "segmentation",
        "name": "ISPRS Potsdam",
        "description": "38 aerial image patches (6000x6000), 6 classes, 5 cm GSD",
        "source": "https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx",
        "size_approx": "~7.4 GB",
        "download_method": "manual",
        "manual_url": "https://www.isprs.org/education/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx",
        "destination": "data/segmentation/potsdam",
        "citation": "ISPRS WG II/4 Benchmark, Potsdam 2D Semantic Labeling",
    },
}


# ---------------------------------------------------------------------------
# Downloader Functions
# ---------------------------------------------------------------------------

def download_direct(urls: list, dest_dir: str, dataset_name: str):
    """Download files from direct HTTP/HTTPS URLs."""
    import requests
    from tqdm import tqdm

    os.makedirs(dest_dir, exist_ok=True)

    for url in urls:
        filename = url.split("/")[-1]
        filepath = os.path.join(dest_dir, filename)

        if os.path.exists(filepath):
            print(f"  [SKIP] {filename} already exists")
            continue

        print(f"  [DOWNLOAD] {filename} from {url}")
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))

            with open(filepath, "wb") as f, tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=filename,
            ) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

            # Auto-extract zip files
            if filepath.endswith(".zip"):
                _extract_zip(filepath, dest_dir)

            print(f"  [OK] {filename}")
        except Exception as e:
            print(f"  [ERROR] Failed to download {filename}: {e}")


def download_kaggle(kaggle_dataset: str, dest_dir: str, dataset_name: str):
    """Download a dataset from Kaggle using the Kaggle API."""
    os.makedirs(dest_dir, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        print(f"  [DOWNLOAD] Kaggle dataset: {kaggle_dataset}")
        api.dataset_download_files(kaggle_dataset, path=dest_dir, unzip=True)
        print(f"  [OK] {dataset_name}")
    except ImportError:
        print(f"  [ERROR] kaggle package not installed. Run: pip install kaggle")
        print(f"  [INFO] Also set up ~/.kaggle/kaggle.json with your API key")
        print(f"  [INFO] Get your key at: https://www.kaggle.com/settings → API → Create New Token")
    except Exception as e:
        print(f"  [ERROR] Kaggle download failed: {e}")
        print(f"  [FALLBACK] Manual download: https://www.kaggle.com/datasets/{kaggle_dataset}")


def download_huggingface(hf_repo: str, dest_dir: str, dataset_name: str):
    """Download a dataset from Hugging Face Hub."""
    os.makedirs(dest_dir, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        print(f"  [DOWNLOAD] HuggingFace repo: {hf_repo}")
        snapshot_download(
            repo_id=hf_repo,
            repo_type="dataset",
            local_dir=dest_dir,
            local_dir_use_symlinks=False,
        )
        print(f"  [OK] {dataset_name}")
    except ImportError:
        print(f"  [ERROR] huggingface_hub not installed. Run: pip install huggingface-hub")
    except Exception as e:
        print(f"  [ERROR] HuggingFace download failed: {e}")
        print(f"  [FALLBACK] Manual download: https://huggingface.co/datasets/{hf_repo}")


def download_gdown(gdrive_id: str, dest_dir: str, dataset_name: str):
    """Download a file from Google Drive using gdown."""
    os.makedirs(dest_dir, exist_ok=True)

    try:
        import gdown

        url = f"https://drive.google.com/uc?id={gdrive_id}"
        output = os.path.join(dest_dir, f"{dataset_name}.zip")

        if os.path.exists(output):
            print(f"  [SKIP] {dataset_name}.zip already exists")
            return

        print(f"  [DOWNLOAD] Google Drive ID: {gdrive_id}")
        gdown.download(url, output, quiet=False)

        if output.endswith(".zip"):
            _extract_zip(output, dest_dir)

        print(f"  [OK] {dataset_name}")
    except ImportError:
        print(f"  [ERROR] gdown not installed. Run: pip install gdown")
    except Exception as e:
        print(f"  [ERROR] Google Drive download failed: {e}")
        print(f"  [FALLBACK] Manual download: https://drive.google.com/uc?id={gdrive_id}")


def handle_manual(manual_url: str, dest_dir: str, dataset_name: str):
    """Print instructions for manually-downloaded datasets."""
    os.makedirs(dest_dir, exist_ok=True)
    print(f"  [MANUAL] This dataset requires manual download or registration.")
    print(f"           URL: {manual_url}")
    print(f"           Save files to: {os.path.abspath(dest_dir)}")


def _extract_zip(zip_path: str, dest_dir: str):
    """Extract a zip file to the destination directory."""
    import zipfile

    print(f"  [EXTRACT] {os.path.basename(zip_path)}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        print(f"  [OK] Extracted to {dest_dir}")
    except zipfile.BadZipFile:
        print(f"  [WARN] {zip_path} is not a valid zip file — may need manual extraction")


# ---------------------------------------------------------------------------
# Sentinel-2 via Google Earth Engine
# ---------------------------------------------------------------------------

def download_sentinel2_gee(dest_dir: str):
    """
    Download sample Sentinel-2 imagery for India using Google Earth Engine.
    Requires: earthengine-api, geemap, and GEE authentication.
    """
    os.makedirs(dest_dir, exist_ok=True)

    try:
        import ee
        import geemap
    except ImportError:
        print("  [ERROR] earthengine-api and/or geemap not installed.")
        print("          Run: pip install earthengine-api geemap")
        return

    # Authenticate and Initialize
    try:
        ee.Initialize()
    except Exception:
        print("  [AUTH] Authenticating with Google Earth Engine...")
        print("         This will open a browser window for OAuth.")
        try:
            ee.Authenticate()
            ee.Initialize()
        except Exception as e:
            print(f"  [ERROR] GEE authentication failed: {e}")
            print("  [INFO] Sign up at: https://signup.earthengine.google.com/")
            return

    # Sample regions of interest (India-centric for SIH context)
    regions = {
        "ludhiana_agriculture": {
            "coords": [75.9271, 30.9010],
            "buffer_m": 10000,
            "description": "Agricultural area in Punjab",
        },
        "mumbai_urban": {
            "coords": [72.8777, 19.0760],
            "buffer_m": 10000,
            "description": "Mumbai urban sprawl monitoring",
        },
        "sundarbans_mangrove": {
            "coords": [88.9400, 21.9497],
            "buffer_m": 15000,
            "description": "Sundarbans mangrove/deforestation",
        },
        "bangalore_urban_growth": {
            "coords": [77.5946, 12.9716],
            "buffer_m": 12000,
            "description": "Bangalore urban expansion",
        },
        "rajasthan_desert": {
            "coords": [70.9000, 26.9124],
            "buffer_m": 10000,
            "description": "Rajasthan solar farm suitability",
        },
    }

    for region_name, config in regions.items():
        print(f"\n  [GEE] Downloading Sentinel-2 for: {region_name}")
        print(f"        {config['description']}")

        try:
            point = ee.Geometry.Point(config["coords"])
            roi = point.buffer(config["buffer_m"]).bounds()

            # Get least-cloudy image from 2024
            collection = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterBounds(roi)
                .filterDate("2024-01-01", "2024-12-31")
                .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 10))
                .sort("CLOUDY_PIXEL_PERCENTAGE")
            )

            image = collection.first()

            if image is None:
                print(f"  [WARN] No cloud-free images found for {region_name}")
                continue

            # Select common bands (B2-Blue, B3-Green, B4-Red, B8-NIR, B11-SWIR1, B12-SWIR2)
            image = image.select(["B2", "B3", "B4", "B8", "B11", "B12"])

            output_path = os.path.join(dest_dir, f"{region_name}_sentinel2.tif")

            if os.path.exists(output_path):
                print(f"  [SKIP] {region_name}_sentinel2.tif already exists")
                continue

            geemap.ee_export_image(
                image,
                filename=output_path,
                scale=10,
                region=roi,
                file_per_band=False,
            )
            print(f"  [OK] Saved: {output_path}")

        except Exception as e:
            print(f"  [ERROR] Failed for {region_name}: {e}")

    print(f"\n  [DONE] Sentinel-2 imagery saved to: {os.path.abspath(dest_dir)}")


# ---------------------------------------------------------------------------
# Download Orchestrator
# ---------------------------------------------------------------------------

DOWNLOAD_HANDLERS = {
    "direct": lambda ds, dest: download_direct(ds["urls"], dest, ds["name"]),
    "kaggle": lambda ds, dest: download_kaggle(ds["kaggle_dataset"], dest, ds["name"]),
    "huggingface": lambda ds, dest: download_huggingface(ds["hf_repo"], dest, ds["name"]),
    "gdown": lambda ds, dest: download_gdown(ds["gdrive_id"], dest, ds["name"]),
    "manual": lambda ds, dest: handle_manual(ds.get("manual_url", ds["source"]), dest, ds["name"]),
}

CATEGORIES = ["vqa", "captioning", "classification", "change_detection", "segmentation", "sentinel2"]


def list_datasets():
    """Print a summary table of all available datasets."""
    print("\n" + "=" * 90)
    print(f"{'Dataset':<22} {'Category':<18} {'Size':<20} {'Method':<12}")
    print("=" * 90)
    for key, ds in DATASET_REGISTRY.items():
        print(f"{key:<22} {ds['category']:<18} {ds['size_approx']:<20} {ds['download_method']:<12}")
    print("-" * 90)
    print(f"{'sentinel2_gee':<22} {'sentinel2':<18} {'~500 MB':<20} {'gee_api':<12}")
    print("=" * 90)
    print(f"\nTotal: {len(DATASET_REGISTRY)} registered datasets + Sentinel-2 GEE pipeline")
    print()


def download_datasets(categories=None, datasets=None, base_dir=None):
    """
    Download datasets filtered by category or specific dataset names.

    Args:
        categories: List of categories to download (None = all)
        datasets: List of specific dataset keys to download (overrides categories)
        base_dir: Base directory for the project (defaults to repo root)
    """
    if base_dir is None:
        # scripts/ -> data/ -> project root
        base_dir = str(Path(__file__).resolve().parent.parent.parent)

    start_time = datetime.now()
    results = {"success": [], "skipped": [], "failed": [], "manual": []}

    print("\n" + "=" * 70)
    print("  SatQuery Dataset Downloader")
    print(f"  Base directory: {base_dir}")
    print(f"  Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Determine which datasets to download
    if datasets:
        targets = {k: v for k, v in DATASET_REGISTRY.items() if k in datasets}
    elif categories:
        targets = {k: v for k, v in DATASET_REGISTRY.items() if v["category"] in categories}
    else:
        targets = DATASET_REGISTRY

    # Download each dataset
    for key, ds_info in targets.items():
        dest = os.path.join(base_dir, ds_info["destination"])
        method = ds_info["download_method"]

        print(f"\n{'─' * 60}")
        print(f"📦 [{ds_info['category'].upper()}] {ds_info['name']}")
        print(f"   Size: {ds_info['size_approx']}  |  Method: {method}")
        print(f"   Destination: {dest}")

        handler = DOWNLOAD_HANDLERS.get(method)
        if handler is None:
            print(f"  [ERROR] Unknown download method: {method}")
            results["failed"].append(key)
            continue

        try:
            handler(ds_info, dest)
            if method == "manual":
                results["manual"].append(key)
            else:
                results["success"].append(key)
        except Exception as e:
            print(f"  [ERROR] {e}")
            results["failed"].append(key)

    # Download Sentinel-2 via GEE if requested
    include_sentinel2 = (
        (categories is None or "sentinel2" in categories)
        and datasets is None
    )
    if include_sentinel2:
        print(f"\n{'─' * 60}")
        print("🛰️  [SENTINEL-2] Downloading sample imagery via Google Earth Engine")
        sentinel_dest = os.path.join(base_dir, "data", "sentinel2", "india")
        try:
            download_sentinel2_gee(sentinel_dest)
            results["success"].append("sentinel2_gee")
        except Exception as e:
            print(f"  [ERROR] Sentinel-2 GEE download failed: {e}")
            results["failed"].append("sentinel2_gee")

    # Summary
    elapsed = datetime.now() - start_time
    print(f"\n{'=' * 70}")
    print("  DOWNLOAD SUMMARY")
    print(f"{'=' * 70}")
    print(f"  ✅ Successful : {len(results['success'])} — {', '.join(results['success']) or 'none'}")
    print(f"  📋 Manual     : {len(results['manual'])} — {', '.join(results['manual']) or 'none'}")
    print(f"  ❌ Failed     : {len(results['failed'])} — {', '.join(results['failed']) or 'none'}")
    print(f"  ⏱️  Elapsed    : {elapsed}")
    print(f"{'=' * 70}\n")

    # Save manifest
    manifest_path = os.path.join(base_dir, "data", "download_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    manifest = {
        "timestamp": start_time.isoformat(),
        "elapsed_seconds": elapsed.total_seconds(),
        "results": results,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Manifest saved to: {manifest_path}")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="SatQuery Dataset Downloader",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python download_all.py                          # Download everything
  python download_all.py --category vqa           # Only VQA datasets
  python download_all.py --category classification captioning
  python download_all.py --dataset eurosat rsicd   # Specific datasets only
  python download_all.py --list                    # List all available datasets
        """,
    )
    parser.add_argument(
        "--list", action="store_true", help="List all available datasets and exit"
    )
    parser.add_argument(
        "--category",
        nargs="+",
        choices=CATEGORIES,
        help="Download only datasets in these categories",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=list(DATASET_REGISTRY.keys()),
        help="Download specific datasets by name",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base project directory (default: auto-detect)",
    )

    args = parser.parse_args()

    if args.list:
        list_datasets()
        return

    download_datasets(
        categories=args.category,
        datasets=args.dataset,
        base_dir=args.base_dir,
    )


if __name__ == "__main__":
    main()
