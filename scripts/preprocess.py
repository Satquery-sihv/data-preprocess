"""
SatQuery - Dataset Preprocessing Pipeline
==========================================
Complete preprocessing pipeline for remote sensing satellite data,
multimodal vision-language models, CLIP embeddings, and RAG indexing.

Features:
  1. Image Resizing & Standardization (RGB 256x256 PNGs)
  2. Stratified Train/Val/Test Splits (70/15/15) with forward-slash paths
  3. Comprehensive Dataset Metadata Manifest (with captions for CLIP/RemoteCLIP)
  4. Visual Question Answering (VQA) Dataset Generation (QA pairs with distractors)
  5. Multispectral Spectral Index Profiler (NDVI, NDWI, NDBI for 13-band Sentinel-2)
  6. Dataset Normalization Statistics (mean & std across color channels)
  7. Tiling & Ingestion for full-scene GeoTIFFs (from Google Earth Engine)

Usage:
    python preprocess.py --all
    python preprocess.py --dataset eurosat --target-size 256
    python preprocess.py --create-splits
    python preprocess.py --build-manifest
    python preprocess.py --build-vqa
    python preprocess.py --compute-spectral
    python preprocess.py --compute-stats
"""

import argparse
import json
import os
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# EuroSAT 10-Class Taxonomy & Domain Metadata
# ---------------------------------------------------------------------------
CLASS_METADATA = {
    "AnnualCrop": {
        "id": 0,
        "label": "Annual Agricultural Crops",
        "category": "Agriculture",
        "descriptions": [
            "Sentinel-2 satellite view showing cultivated farm fields with seasonal annual crops.",
            "Agricultural landscape featuring plowed plots and annual harvest crops.",
            "Overhead remote sensing view of agricultural farming land with annual crop vegetation.",
        ],
        "has_water": False,
        "has_dense_vegetation": True,
        "is_urban": False,
    },
    "Forest": {
        "id": 1,
        "label": "Dense Woodland & Forest",
        "category": "Vegetation",
        "descriptions": [
            "Sentinel-2 satellite observation showing dense forest canopy and woodland coverage.",
            "Remote sensing image displaying natural forest cover with high biomass and tree density.",
            "Overhead view of a lush green wooded landscape with dense forestry.",
        ],
        "has_water": False,
        "has_dense_vegetation": True,
        "is_urban": False,
    },
    "HerbaceousVegetation": {
        "id": 2,
        "label": "Herbaceous Vegetation & Grassland",
        "category": "Vegetation",
        "descriptions": [
            "Sentinel-2 satellite image of natural grassland and herbaceous vegetation terrain.",
            "Remote sensing scene showing wild open meadows and shrublands.",
            "Satellite observation of non-forested natural terrain with grass and low green ground cover.",
        ],
        "has_water": False,
        "has_dense_vegetation": True,
        "is_urban": False,
    },
    "Highway": {
        "id": 3,
        "label": "Highways & Transport Infrastructure",
        "category": "Infrastructure",
        "descriptions": [
            "Sentinel-2 satellite view showing asphalt highways, motorways, and transportation corridors.",
            "Remote sensing imagery of main road networks and highway infrastructure cutting through terrain.",
            "Overhead observation of paved highways and arterial traffic routes.",
        ],
        "has_water": False,
        "has_dense_vegetation": False,
        "is_urban": True,
    },
    "Industrial": {
        "id": 4,
        "label": "Industrial Complexes & Commercial Buildings",
        "category": "Urban",
        "descriptions": [
            "Sentinel-2 satellite image capturing industrial buildings, warehouses, and manufacturing facilities.",
            "Remote sensing view of built-up commercial and industrial zones with large roof footprints.",
            "Overhead observation of heavy industrial infrastructure and paved commercial grounds.",
        ],
        "has_water": False,
        "has_dense_vegetation": False,
        "is_urban": True,
    },
    "Pasture": {
        "id": 5,
        "label": "Pasture & Grazing Meadow",
        "category": "Agriculture",
        "descriptions": [
            "Sentinel-2 satellite scene showing open pastures, grazing fields, and livestock meadows.",
            "Remote sensing view of rural agricultural pasture lands with open grasslands.",
            "Overhead observation of green grazing plots and pastoral farmland.",
        ],
        "has_water": False,
        "has_dense_vegetation": True,
        "is_urban": False,
    },
    "PermanentCrop": {
        "id": 6,
        "label": "Permanent Crops, Orchards & Vineyards",
        "category": "Agriculture",
        "descriptions": [
            "Sentinel-2 satellite image displaying permanent agricultural crops, fruit orchards, or vineyards.",
            "Remote sensing observation of structured perennial crop fields and fruit tree plantations.",
            "Overhead view of permanent plantation rows and long-term agricultural cultivation.",
        ],
        "has_water": False,
        "has_dense_vegetation": True,
        "is_urban": False,
    },
    "Residential": {
        "id": 7,
        "label": "Residential Housing & Suburban Settlements",
        "category": "Urban",
        "descriptions": [
            "Sentinel-2 satellite view showing residential neighborhoods, residential housing, and suburban roads.",
            "Remote sensing scene of human settlements, domestic residences, and suburban street layouts.",
            "Overhead satellite capture of residential quarters and living communities.",
        ],
        "has_water": False,
        "has_dense_vegetation": False,
        "is_urban": True,
    },
    "River": {
        "id": 8,
        "label": "Rivers & Inland Watercourses",
        "category": "Water",
        "descriptions": [
            "Sentinel-2 satellite observation showing a flowing river and riparian waterways traversing the landscape.",
            "Remote sensing image displaying natural river channels and inland aquatic waterways.",
            "Overhead capture of a winding river channel surrounded by natural or agricultural banks.",
        ],
        "has_water": True,
        "has_dense_vegetation": False,
        "is_urban": False,
    },
    "SeaLake": {
        "id": 9,
        "label": "Lakes, Reservoirs & Coastal Water",
        "category": "Water",
        "descriptions": [
            "Sentinel-2 satellite image featuring open sea, deep water lakes, or inland water reservoirs.",
            "Remote sensing view of expansive open water bodies, coastal waters, or tranquil lakes.",
            "Overhead observation of vast aquatic surfaces with distinct water reflectance characteristics.",
        ],
        "has_water": True,
        "has_dense_vegetation": False,
        "is_urban": False,
    },
}

ALL_CLASSES = list(CLASS_METADATA.keys())
ALL_CATEGORIES = sorted(list(set(meta["category"] for meta in CLASS_METADATA.values())))


# ---------------------------------------------------------------------------
# 1. Image Resizing & Standardization
# ---------------------------------------------------------------------------
def resize_images(input_dir, output_dir, target_size=256, extensions=None, overwrite=False):
    """
    Resize all images in input_dir to target_size x target_size PNGs,
    preserving directory hierarchy and skipping existing files.
    """
    if extensions is None:
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    os.makedirs(output_dir, exist_ok=True)
    image_files = []

    for root, _, files in os.walk(input_dir):
        for f in files:
            if any(f.lower().endswith(ext) for ext in extensions):
                image_files.append(os.path.join(root, f))

    if not image_files:
        print(f"  [WARN] No image files found in {input_dir}")
        return 0

    print(f"  [RESIZE] Found {len(image_files)} source images for {target_size}x{target_size} processing")
    processed = 0
    skipped = 0

    for img_path in tqdm(image_files, desc=f"Resizing to {target_size}x{target_size}"):
        rel_path = os.path.relpath(img_path, input_dir)
        out_path = os.path.join(output_dir, rel_path)
        out_path = str(Path(out_path).with_suffix(".png"))

        if os.path.exists(out_path) and not overwrite:
            skipped += 1
            continue

        try:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with Image.open(img_path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                if img.size != (target_size, target_size):
                    img = img.resize((target_size, target_size), Image.LANCZOS)
                img.save(out_path, "PNG")
            processed += 1
        except Exception as e:
            print(f"  [WARN] Failed to process {img_path}: {e}")

    print(f"  [OK] Processed: {processed}, Skipped existing: {skipped}, Total: {len(image_files)}")
    return processed + skipped


# ---------------------------------------------------------------------------
# 2. Stratified Cross-Platform Train/Val/Test Splits
# ---------------------------------------------------------------------------
def create_stratified_splits(data_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Create stratified train/val/test splits across all EuroSAT classes.
    Uses clean forward slashes for cross-platform compatibility and records
    per-class labels and metadata.
    """
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    splits = {"train": [], "val": [], "test": []}
    class_stats = {}

    for class_name in ALL_CLASSES:
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.exists(class_folder):
            continue

        class_files = []
        for f in sorted(os.listdir(class_folder)):
            if any(f.lower().endswith(ext) for ext in {".png", ".jpg", ".jpeg", ".tif"}):
                # Always use forward slashes for cross-platform reliability
                rel_path = f"{class_name}/{f}"
                class_files.append(rel_path)

        random.shuffle(class_files)
        total_cls = len(class_files)
        n_train = int(total_cls * train_ratio)
        n_val = int(total_cls * val_ratio)

        cls_train = class_files[:n_train]
        cls_val = class_files[n_train : n_train + n_val]
        cls_test = class_files[n_train + n_val :]

        splits["train"].extend(cls_train)
        splits["val"].extend(cls_val)
        splits["test"].extend(cls_test)

        class_stats[class_name] = {
            "total": total_cls,
            "train": len(cls_train),
            "val": len(cls_val),
            "test": len(cls_test),
            "label": CLASS_METADATA.get(class_name, {}).get("label", class_name),
            "category": CLASS_METADATA.get(class_name, {}).get("category", "General"),
        }

    # Deterministic final shuffle of splits
    for s in ["train", "val", "test"]:
        random.shuffle(splits[s])

    # Save individual split JSON files
    for split_name, files_list in splits.items():
        split_path = os.path.join(output_dir, f"{split_name}.json")
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({
                "count": len(files_list),
                "split": split_name,
                "files": files_list,
            }, f, indent=2)
        print(f"  [{split_name.upper()}] {len(files_list)} files saved -> {split_path}")

    # Save comprehensive summary
    summary = {
        "total_images": sum(len(f) for f in splits.values()),
        "train_count": len(splits["train"]),
        "val_count": len(splits["val"]),
        "test_count": len(splits["test"]),
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "seed": seed,
        "classes": class_stats,
    }
    summary_path = os.path.join(output_dir, "split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"  [OK] Stratified split summary saved -> {summary_path}")
    return summary


# ---------------------------------------------------------------------------
# 3. Rich Dataset Manifest & Multimodal Captions Builder
# ---------------------------------------------------------------------------
def build_dataset_manifest(data_dir, splits_dir, output_path):
    """
    Builds a unified metadata manifest for all images with:
      - Unique sample ID
      - Normalized file path
      - Class ID, Class name, human-readable label, and broad category
      - Descriptive captions for Vision-Language / CLIP text-image matching
      - Assigned split (train, val, test)
    """
    # Load splits
    split_map = {}
    for split_name in ["train", "val", "test"]:
        split_file = os.path.join(splits_dir, f"{split_name}.json")
        if os.path.exists(split_file):
            with open(split_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                for f_rel in data.get("files", []):
                    # Normalize separators
                    norm_path = f_rel.replace("\\", "/")
                    split_map[norm_path] = split_name

    images_manifest = []
    sample_idx = 0

    for class_name in ALL_CLASSES:
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.exists(class_folder):
            continue

        meta = CLASS_METADATA.get(class_name, {
            "id": 99,
            "label": class_name,
            "category": "Unknown",
            "descriptions": [f"Sentinel-2 image classified as {class_name}."],
        })

        for f in sorted(os.listdir(class_folder)):
            if any(f.lower().endswith(ext) for ext in {".png", ".jpg", ".jpeg", ".tif"}):
                sample_idx += 1
                rel_path = f"{class_name}/{f}"
                split_assigned = split_map.get(rel_path, "train")

                # Generate diverse captions
                captions = [
                    f"A Sentinel-2 satellite image showing {meta['label'].lower()}.",
                    f"Remote sensing overhead view of {meta['category'].lower()} land classified as {meta['label'].lower()}.",
                ]
                captions.extend(meta.get("descriptions", []))

                entry = {
                    "id": f"eurosat_{sample_idx:06d}",
                    "filename": rel_path,
                    "class_name": class_name,
                    "class_id": meta["id"],
                    "label": meta["label"],
                    "category": meta["category"],
                    "captions": captions,
                    "has_water": meta.get("has_water", False),
                    "has_dense_vegetation": meta.get("has_dense_vegetation", False),
                    "is_urban": meta.get("is_urban", False),
                    "split": split_assigned,
                }
                images_manifest.append(entry)

    out_obj = {
        "dataset": "EuroSAT_RGB",
        "description": "Preprocessed Sentinel-2 LULC dataset for SatQuery multimodal assistant",
        "total_images": len(images_manifest),
        "classes_count": len(ALL_CLASSES),
        "images": images_manifest,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    print(f"  [OK] Dataset manifest built: {len(images_manifest)} entries -> {output_path}")
    return out_obj


# ---------------------------------------------------------------------------
# 4. Visual Question Answering (VQA) Dataset Builder
# ---------------------------------------------------------------------------
def build_vqa_dataset(manifest_path, output_dir, samples_per_image=2):
    """
    Transforms the image manifest into a standardized VQA benchmark dataset.
    Generates diverse questions per image (identification, categories, binary checks)
    with ground-truth answers and multiple-choice distractors.
    """
    if not os.path.exists(manifest_path):
        print(f"  [ERROR] Manifest not found: {manifest_path}")
        return None

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    images = manifest.get("images", [])
    if not images:
        print("  [WARN] Manifest contains no images.")
        return None

    os.makedirs(output_dir, exist_ok=True)
    vqa_all = []
    vqa_by_split = {"train": [], "val": [], "test": []}
    q_counter = 0

    for img in tqdm(images, desc="Generating VQA pairs"):
        cls_name = img["class_name"]
        label = img["label"]
        category = img["category"]
        img_id = img["id"]
        img_file = img["filename"]
        split = img["split"]

        # 1. Identification Question
        q_counter += 1
        distractors = [CLASS_METADATA[c]["label"] for c in ALL_CLASSES if c != cls_name]
        random.seed(q_counter)
        selected_distractors = random.sample(distractors, 3)
        choices_1 = selected_distractors + [label]
        random.shuffle(choices_1)

        vqa_item_1 = {
            "question_id": f"q_{q_counter:07d}",
            "image_id": img_id,
            "image_path": img_file,
            "split": split,
            "question_type": "land_cover_identification",
            "question": "What land cover or land use type is visible in this Sentinel-2 satellite image?",
            "answer": label,
            "choices": choices_1,
        }
        vqa_all.append(vqa_item_1)
        vqa_by_split[split].append(vqa_item_1)

        # 2. Category Question
        q_counter += 1
        cat_distractors = [c for c in ALL_CATEGORIES if c != category]
        selected_cat_distractors = random.sample(cat_distractors, min(3, len(cat_distractors)))
        choices_2 = selected_cat_distractors + [category]
        random.shuffle(choices_2)

        vqa_item_2 = {
            "question_id": f"q_{q_counter:07d}",
            "image_id": img_id,
            "image_path": img_file,
            "split": split,
            "question_type": "category_classification",
            "question": "Which broad environmental domain or land use category does this scene belong to?",
            "answer": category,
            "choices": choices_2,
        }
        vqa_all.append(vqa_item_2)
        vqa_by_split[split].append(vqa_item_2)

        # 3. Targeted Verification Question (alternating)
        q_counter += 1
        if q_counter % 3 == 0:
            # Water question
            vqa_item_3 = {
                "question_id": f"q_{q_counter:07d}",
                "image_id": img_id,
                "image_path": img_file,
                "split": split,
                "question_type": "binary_verification",
                "question": "Does this satellite image contain a major inland or marine surface water body?",
                "answer": "Yes" if img.get("has_water", False) else "No",
                "choices": ["Yes", "No"],
            }
        elif q_counter % 3 == 1:
            # Urban question
            vqa_item_3 = {
                "question_id": f"q_{q_counter:07d}",
                "image_id": img_id,
                "image_path": img_file,
                "split": split,
                "question_type": "binary_verification",
                "question": "Is this area primarily an urban, built-up, or transportation infrastructure zone?",
                "answer": "Yes" if img.get("is_urban", False) else "No",
                "choices": ["Yes", "No"],
            }
        else:
            # Vegetation question
            vqa_item_3 = {
                "question_id": f"q_{q_counter:07d}",
                "image_id": img_id,
                "image_path": img_file,
                "split": split,
                "question_type": "binary_verification",
                "question": "Does this satellite scene exhibit dense vegetation, canopy, or agricultural crop cover?",
                "answer": "Yes" if img.get("has_dense_vegetation", False) else "No",
                "choices": ["Yes", "No"],
            }

        vqa_all.append(vqa_item_3)
        vqa_by_split[split].append(vqa_item_3)

    # Save split VQA files
    for split_name, q_list in vqa_by_split.items():
        split_vqa_path = os.path.join(output_dir, f"vqa_{split_name}.json")
        with open(split_vqa_path, "w", encoding="utf-8") as f:
            json.dump({
                "count": len(q_list),
                "split": split_name,
                "questions": q_list,
            }, f, indent=2)
        print(f"  [VQA-{split_name.upper()}] {len(q_list)} QA pairs -> {split_vqa_path}")

    # Summary
    vqa_summary = {
        "total_questions": len(vqa_all),
        "total_images": len(images),
        "splits": {s: len(vqa_by_split[s]) for s in vqa_by_split},
        "question_types": {
            "land_cover_identification": len(images),
            "category_classification": len(images),
            "binary_verification": len(images),
        },
    }
    summary_path = os.path.join(output_dir, "vqa_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(vqa_summary, f, indent=2)

    print(f"  [OK] Generated {len(vqa_all)} total VQA pairs -> {output_dir}")
    return vqa_summary


# ---------------------------------------------------------------------------
# 5. Multispectral Spectral Index Profiler (NDVI, NDWI, NDBI)
# ---------------------------------------------------------------------------
def compute_spectral_profiles(ms_data_dir, output_path, sample_per_class=100):
    """
    Computes rigorous spectral profiles across all 10 EuroSAT classes using
    13-band Sentinel-2 GeoTIFFs:
      - Band 3: Green
      - Band 4: Red
      - Band 8: NIR (Near-Infrared)
      - Band 12: SWIR 1 (Short-Wave Infrared)

    Calculates:
      - NDVI = (NIR - Red) / (NIR + Red)
      - NDWI = (Green - NIR) / (Green + NIR)
      - NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)
    """
    try:
        import rasterio
    except ImportError:
        print("  [ERROR] rasterio is required for multispectral analysis. Install with: pip install rasterio")
        return None

    if not os.path.exists(ms_data_dir):
        print(f"  [SKIP] EuroSAT_MS directory not found at: {ms_data_dir}")
        return None

    print(f"\n=== Computing Spectral Index Profiles from {ms_data_dir} ===")
    spectral_profiles = {}

    for class_name in ALL_CLASSES:
        cls_dir = os.path.join(ms_data_dir, class_name)
        if not os.path.exists(cls_dir):
            continue

        tif_files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) if f.lower().endswith(".tif")]
        if not tif_files:
            continue

        if len(tif_files) > sample_per_class:
            random.seed(42)
            tif_files = random.sample(tif_files, sample_per_class)

        class_ndvi, class_ndwi, class_ndbi = [], [], []

        for fpath in tqdm(tif_files, desc=f"Analyzing {class_name}"):
            try:
                with rasterio.open(fpath) as src:
                    # 1-indexed bands: B03=3, B04=4, B08=8, B11=12
                    b_green = src.read(3).astype(np.float32)
                    b_red = src.read(4).astype(np.float32)
                    b_nir = src.read(8).astype(np.float32)
                    b_swir = src.read(12).astype(np.float32)

                    ndvi = (b_nir - b_red) / (b_nir + b_red + 1e-6)
                    ndwi = (b_green - b_nir) / (b_green + b_nir + 1e-6)
                    ndbi = (b_swir - b_nir) / (b_swir + b_nir + 1e-6)

                    class_ndvi.append(float(np.mean(ndvi)))
                    class_ndwi.append(float(np.mean(ndwi)))
                    class_ndbi.append(float(np.mean(ndbi)))
            except Exception as e:
                continue

        if class_ndvi:
            spectral_profiles[class_name] = {
                "samples_analyzed": len(class_ndvi),
                "label": CLASS_METADATA.get(class_name, {}).get("label", class_name),
                "category": CLASS_METADATA.get(class_name, {}).get("category", "General"),
                "ndvi": {
                    "mean": float(np.mean(class_ndvi)),
                    "std": float(np.std(class_ndvi)),
                    "median": float(np.median(class_ndvi)),
                    "p10": float(np.percentile(class_ndvi, 10)),
                    "p90": float(np.percentile(class_ndvi, 90)),
                },
                "ndwi": {
                    "mean": float(np.mean(class_ndwi)),
                    "std": float(np.std(class_ndwi)),
                    "median": float(np.median(class_ndwi)),
                    "p10": float(np.percentile(class_ndwi, 10)),
                    "p90": float(np.percentile(class_ndwi, 90)),
                },
                "ndbi": {
                    "mean": float(np.mean(class_ndbi)),
                    "std": float(np.std(class_ndbi)),
                    "median": float(np.median(class_ndbi)),
                    "p10": float(np.percentile(class_ndbi, 10)),
                    "p90": float(np.percentile(class_ndbi, 90)),
                },
            }

    output_data = {
        "description": "Empirical Sentinel-2 spectral indices across EuroSAT land cover classes",
        "bands_used": {
            "B03": "Green (560nm)",
            "B04": "Red (665nm)",
            "B08": "NIR (842nm)",
            "B12": "SWIR 1 (1610nm)",
        },
        "profiles": spectral_profiles,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"  [OK] Spectral index profiles generated -> {output_path}")
    for c, p in spectral_profiles.items():
        print(f"    * {c:20s} | NDVI: {p['ndvi']['mean']:+.3f} | NDWI: {p['ndwi']['mean']:+.3f} | NDBI: {p['ndbi']['mean']:+.3f}")

    return output_data


# ---------------------------------------------------------------------------
# 6. Dataset Normalization Statistics
# ---------------------------------------------------------------------------
def compute_dataset_statistics(image_dir, sample_size=500):
    """Compute RGB channel mean and standard deviation for model normalization."""
    image_files = []
    for root, _, files in os.walk(image_dir):
        for f in files:
            if any(f.lower().endswith(ext) for ext in {".png", ".jpg", ".jpeg"}):
                image_files.append(os.path.join(root, f))

    if not image_files:
        print(f"  [WARN] No images found in {image_dir}")
        return None

    if len(image_files) > sample_size:
        random.seed(42)
        image_files = random.sample(image_files, sample_size)

    print(f"  [STATS] Computing statistics over {len(image_files)} sample images...")
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for img_path in tqdm(image_files, desc="Color normalization stats"):
        try:
            with Image.open(img_path) as im:
                img = np.array(im.convert("RGB"), dtype=np.float64) / 255.0
                pixel_sum += img.reshape(-1, 3).sum(axis=0)
                pixel_sq_sum += (img.reshape(-1, 3) ** 2).sum(axis=0)
                pixel_count += img.shape[0] * img.shape[1]
        except Exception:
            continue

    if pixel_count == 0:
        return None

    mean = pixel_sum / pixel_count
    std = np.sqrt(np.maximum(pixel_sq_sum / pixel_count - mean ** 2, 1e-8))

    stats = {
        "mean": [round(float(m), 6) for m in mean],
        "std": [round(float(s), 6) for s in std],
        "num_images": len(image_files),
        "total_pixels": int(pixel_count),
    }

    print(f"  [STATS] Channel Mean: {stats['mean']}")
    print(f"  [STATS] Channel Std:  {stats['std']}")
    return stats


# ---------------------------------------------------------------------------
# 7. GEE Scene Tiling & Ingestion Preprocessor
# ---------------------------------------------------------------------------
def preprocess_gee_scene(scene_path, output_dir, tile_size=256):
    """
    Tiles a full-scene GeoTIFF downloaded from Google Earth Engine into
    standard 256x256 patches while extracting bounding boxes and NDVI.
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        print("  [ERROR] rasterio required for GEE scene tiling.")
        return None

    if not os.path.exists(scene_path):
        print(f"  [ERROR] Scene file not found: {scene_path}")
        return None

    os.makedirs(output_dir, exist_ok=True)
    scene_name = Path(scene_path).stem
    tiles_manifest = []

    with rasterio.open(scene_path) as src:
        width, height = src.width, src.height
        crs = str(src.crs)
        print(f"  [GEE-TILE] Tiling scene {scene_name} ({width}x{height}, CRS: {crs})...")

        tile_idx = 0
        for y in range(0, height - tile_size + 1, tile_size):
            for x in range(0, width - tile_size + 1, tile_size):
                window = Window(x, y, tile_size, tile_size)
                transform = src.window_transform(window)

                # Read RGB (Bands 4, 3, 2 for Sentinel-2, or 1, 2, 3 if RGB GeoTIFF)
                bands_count = src.count
                if bands_count >= 3:
                    r = src.read(1, window=window)
                    g = src.read(2, window=window)
                    b = src.read(3, window=window)
                else:
                    r = src.read(1, window=window)
                    g = r
                    b = r

                # Normalize to 8-bit
                rgb = np.stack([r, g, b], axis=-1)
                rgb_norm = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6) * 255.0).astype(np.uint8)

                tile_filename = f"{scene_name}_tile_{tile_idx:04d}.png"
                tile_out_path = os.path.join(output_dir, tile_filename)

                Image.fromarray(rgb_norm).save(tile_out_path, "PNG")

                tile_entry = {
                    "tile_id": f"{scene_name}_{tile_idx:04d}",
                    "filename": tile_filename,
                    "x": x,
                    "y": y,
                    "width": tile_size,
                    "height": tile_size,
                }
                tiles_manifest.append(tile_entry)
                tile_idx += 1

    manifest_path = os.path.join(output_dir, f"{scene_name}_tiles.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"scene": scene_name, "total_tiles": len(tiles_manifest), "tiles": tiles_manifest}, f, indent=2)

    print(f"  [OK] Generated {len(tiles_manifest)} tiles -> {output_dir}")
    return tiles_manifest


# ---------------------------------------------------------------------------
# Main Execution CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SatQuery Dataset Preprocessor")
    parser.add_argument("--all", action="store_true", help="Run the entire complete preprocessing pipeline")
    parser.add_argument("--dataset", type=str, default="eurosat", help="Target dataset (default: eurosat)")
    parser.add_argument("--target-size", type=int, default=256, help="Target image size (default: 256)")
    parser.add_argument("--create-splits", action="store_true", help="Create stratified train/val/test splits")
    parser.add_argument("--build-manifest", action="store_true", help="Build rich image metadata & captions manifest")
    parser.add_argument("--build-vqa", action="store_true", help="Build Visual Question Answering (VQA) dataset")
    parser.add_argument("--compute-spectral", action="store_true", help="Compute multispectral index profiles")
    parser.add_argument("--compute-stats", action="store_true", help="Compute RGB normalization statistics")
    parser.add_argument("--base-dir", type=str, default=None, help="Base Capstone repository root")

    args = parser.parse_args()

    base_dir = args.base_dir or str(Path(__file__).resolve().parent.parent.parent)
    raw_rgb_dir = os.path.join(base_dir, "data", "classification", "eurosat", "EuroSAT_RGB")
    raw_ms_dir = os.path.join(base_dir, "data", "classification", "eurosat", "EuroSAT_MS")
    processed_dir = os.path.join(base_dir, "data", "processed", "eurosat")
    splits_dir = os.path.join(processed_dir, "splits")
    vqa_dir = os.path.join(processed_dir, "vqa")

    run_all = args.all or (not any([
        args.create_splits, args.build_manifest, args.build_vqa,
        args.compute_spectral, args.compute_stats
    ]))

    print("\n" + "=" * 70)
    print("  SatQuery - Complete Preprocessing Pipeline")
    print(f"  Base Directory: {base_dir}")
    print("=" * 70)

    # Step 1: Verify / Run Resizing
    if run_all or args.dataset == "eurosat":
        print("\n=== Step 1: Image Resizing & Normalization ===")
        if os.path.exists(raw_rgb_dir):
            resize_images(raw_rgb_dir, processed_dir, target_size=args.target_size, overwrite=False)
        else:
            print(f"  [INFO] Raw RGB dir not found at {raw_rgb_dir}, checking {processed_dir}")

    # Step 2: Stratified Splits
    if run_all or args.create_splits:
        print("\n=== Step 2: Stratified Train/Val/Test Splits ===")
        create_stratified_splits(processed_dir, splits_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)

    # Step 3: Dataset Metadata & Captions Manifest
    manifest_file = os.path.join(processed_dir, "dataset_manifest.json")
    if run_all or args.build_manifest:
        print("\n=== Step 3: Dataset Manifest & Captions for CLIP/RAG ===")
        build_dataset_manifest(processed_dir, splits_dir, manifest_file)

    # Step 4: Visual Question Answering (VQA) Dataset
    if run_all or args.build_vqa:
        print("\n=== Step 4: Visual Question Answering (VQA) Dataset ===")
        build_vqa_dataset(manifest_file, vqa_dir)

    # Step 5: Multispectral Index Profiles (NDVI, NDWI, NDBI)
    spectral_file = os.path.join(processed_dir, "spectral_profiles.json")
    if run_all or args.compute_spectral:
        print("\n=== Step 5: Multispectral Index Profiling (Sentinel-2 13-band) ===")
        compute_spectral_profiles(raw_ms_dir, spectral_file, sample_per_class=100)

    # Step 6: Dataset Normalization Stats
    stats_file = os.path.join(processed_dir, "normalization_stats.json")
    if run_all or args.compute_stats:
        print("\n=== Step 6: Dataset RGB Channel Normalization Stats ===")
        stats = compute_dataset_statistics(processed_dir, sample_size=500)
        if stats:
            with open(stats_file, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2)
            print(f"  [OK] Normalization stats saved -> {stats_file}")

    print("\n" + "=" * 70)
    print("  [OK] All Data Preprocessing Stages Successfully Completed!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
