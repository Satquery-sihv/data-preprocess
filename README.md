# SatQuery - Data Preprocessing & Pipeline

Automated dataset acquisition, validation, preprocessing, and synthetic VQA generation pipeline for **SatQuery** (Multimodal Satellite Image Querying & Remote Sensing VLM system).

---

## 🛰️ Repository Overview

This repository contains the complete preprocessing toolchain, data verification routines, dataset manifests, and question-answering pair generators used across the SatQuery pipeline.

### Directory Structure

```
.
├── manifests/
│   └── eurosat/
│       ├── splits/
│       │   ├── train.json               # EuroSAT train split (80%)
│       │   ├── val.json                 # EuroSAT validation split (10%)
│       │   ├── test.json                # EuroSAT test split (10%)
│       │   └── split_summary.json       # Distribution and counts
│       ├── vqa/
│       │   ├── vqa_train.json           # Synthesized VQA questions/answers (train)
│       │   ├── vqa_val.json             # Synthesized VQA questions/answers (val)
│       │   ├── vqa_test.json            # Synthesized VQA questions/answers (test)
│       │   └── vqa_summary.json         # VQA question category breakdown
│       ├── dataset_manifest.json        # Comprehensive tile-level metadata
│       ├── normalization_stats.json     # Mean & standard deviation per band
│       └── spectral_profiles.json       # Band profile signatures per landcover class
├── scripts/
│   ├── download_all.py                  # Automated multi-dataset downloader with fallback mirrors
│   ├── download_sentinel2.py            # Direct Sentinel-2 L2A tile fetcher via Planetary Computer / Copernicus
│   ├── preprocess.py                    # Tile normalization, spectral index calculation, splitting & VQA generation
│   └── verify_datasets.py               # Integrity & checksum verification
├── download_manifest.json               # Upstream dataset URLs, SHA256 checksums, and expected sizes
├── verification_report.json             # Diagnostic verification log from dataset verification
└── requirements_data.txt                # Python environment dependencies
```

---

## 🚀 Setup & Installation

### 1. Requirements

Python 3.10+ is recommended. Install required packages:

```bash
pip install -r requirements_data.txt
```

Key dependencies:
* `torch`, `torchvision`
* `rasterio`, `rioxarray`, `tifffile` (for multi-band GeoTIFF handling)
* `albumentations`, `opencv-python`, `Pillow`
* `pandas`, `numpy`, `scipy`
* `pystac-client`, `planetary-computer` (for live Sentinel-2 satellite queries)

---

## 🔄 End-to-End Workflow

### Step 1: Download Datasets
Run the automated downloader to fetch the necessary remote sensing datasets (EuroSAT RGB, EuroSAT Multi-spectral, and RSVQA LR):

```bash
python scripts/download_all.py --output_dir ./data
```

### Step 2: Verify Checksums & File Integrity
Verify downloaded archives against expected SHA-256 hashes:

```bash
python scripts/verify_datasets.py --data_dir ./data
```

### Step 3: Run Preprocessing & Generate VQA Manifests
Normalize images, calculate spectral indices (NDVI, NDWI, NDBI), partition into stratified train/val/test splits, and synthesize remote sensing VQA pairs:

```bash
python scripts/preprocess.py --input_dir ./data --output_dir ./data/processed
```

---

## 📊 Precomputed Manifests & Metadata

For direct training without re-downloading raw archives:
* **`manifests/eurosat/splits/`**: Exact train/val/test partitions ensuring reproducibility across experiments.
* **`manifests/eurosat/vqa/`**: Natural-language question/answer pairs generated for remote sensing visual question answering tasks.
* **`manifests/eurosat/spectral_profiles.json`**: Pre-calculated mean spectral reflectances across 10 classes across all Sentinel-2 optical bands.
* **`manifests/eurosat/normalization_stats.json`**: Channel-wise mean and standard deviations for RGB and multispectral tensors.
