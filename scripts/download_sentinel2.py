"""
SatQuery - Sentinel-2 Advanced Downloader
==========================================
Download Sentinel-2 imagery from Google Earth Engine with
cloud masking, spectral index computation (NDVI, NDBI, NDWI),
and multi-temporal composites.

Usage:
    python download_sentinel2.py --region ludhiana --year 2024
    python download_sentinel2.py --region custom --lat 28.6139 --lon 77.2090 --name delhi
    python download_sentinel2.py --all-regions --years 2020 2022 2024
"""

import argparse
import os
import json
from pathlib import Path
from datetime import datetime


def check_gee_deps():
    """Check and import GEE dependencies."""
    try:
        import ee
        import geemap
        return ee, geemap
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("Install with: pip install earthengine-api geemap")
        raise SystemExit(1)


def authenticate_gee(ee):
    """Authenticate and initialize Google Earth Engine."""
    try:
        ee.Initialize()
        print("[OK] GEE already authenticated and initialized")
    except Exception:
        print("[AUTH] Authenticating with Google Earth Engine...")
        print("       This will open a browser window for OAuth consent.")
        try:
            ee.Authenticate()
            ee.Initialize()
            print("[OK] GEE authentication successful")
        except Exception as e:
            print(f"[ERROR] GEE authentication failed: {e}")
            print("[INFO] Sign up at: https://signup.earthengine.google.com/")
            print("[INFO] Create a GCP project at: https://console.cloud.google.com/")
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# Predefined Regions of Interest (India-focused for SIH 2026)
# ---------------------------------------------------------------------------
REGIONS = {
    "ludhiana": {
        "lat": 30.9010, "lon": 75.9271, "buffer_km": 10,
        "description": "Punjab agriculture — wheat/rice crop monitoring",
    },
    "mumbai": {
        "lat": 19.0760, "lon": 72.8777, "buffer_km": 12,
        "description": "Mumbai — urban sprawl and coastal change",
    },
    "bangalore": {
        "lat": 12.9716, "lon": 77.5946, "buffer_km": 15,
        "description": "Bangalore — rapid urban expansion tracking",
    },
    "sundarbans": {
        "lat": 21.9497, "lon": 88.9400, "buffer_km": 20,
        "description": "Sundarbans — mangrove deforestation and sea level change",
    },
    "rajasthan_thar": {
        "lat": 26.9124, "lon": 70.9000, "buffer_km": 12,
        "description": "Thar Desert — solar farm suitability and desertification",
    },
    "delhi": {
        "lat": 28.6139, "lon": 77.2090, "buffer_km": 15,
        "description": "Delhi NCR — urban heat island and air quality proxy",
    },
    "kerala_coast": {
        "lat": 9.9312, "lon": 76.2673, "buffer_km": 10,
        "description": "Kerala coast — flood mapping and monsoon impact",
    },
    "amazon_sample": {
        "lat": -3.4653, "lon": -62.2159, "buffer_km": 20,
        "description": "Amazon Rainforest sample — deforestation benchmark",
    },
    "aral_sea": {
        "lat": 45.0000, "lon": 58.5000, "buffer_km": 50,
        "description": "Aral Sea — water body change detection benchmark",
    },
    "punjab_agriculture": {
        "lat": 31.1471, "lon": 75.3412, "buffer_km": 15,
        "description": "Punjab farmlands — NDVI crop health monitoring",
    },
}


def cloud_mask_s2(image, ee):
    """Apply cloud masking to Sentinel-2 SR image using QA60 band."""
    qa = image.select("QA60")
    # Bits 10 and 11 are clouds and cirrus respectively
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask)


def add_spectral_indices(image, ee):
    """Add NDVI, NDBI, NDWI, and EVI bands to a Sentinel-2 image."""
    # NDVI = (NIR - Red) / (NIR + Red) → vegetation health
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")

    # NDBI = (SWIR - NIR) / (SWIR + NIR) → built-up areas
    ndbi = image.normalizedDifference(["B11", "B8"]).rename("NDBI")

    # NDWI = (Green - NIR) / (Green + NIR) → water bodies
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")

    # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1) → enhanced vegetation
    evi = image.expression(
        "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
        {
            "NIR": image.select("B8"),
            "RED": image.select("B4"),
            "BLUE": image.select("B2"),
        },
    ).rename("EVI")

    return image.addBands([ndvi, ndbi, ndwi, evi])


def download_region(
    ee, geemap, region_name, region_config, year, output_dir, bands=None, scale=10
):
    """Download Sentinel-2 imagery for a specific region and year."""
    lat = region_config["lat"]
    lon = region_config["lon"]
    buffer_m = region_config["buffer_km"] * 1000

    point = ee.Geometry.Point([lon, lat])
    roi = point.buffer(buffer_m).bounds()

    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"

    print(f"\n  🛰️  {region_name} ({year})")
    print(f"      {region_config['description']}")
    print(f"      Center: ({lat}, {lon}), Buffer: {region_config['buffer_km']}km")

    # Build collection with cloud masking
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 15))
        .map(lambda img: cloud_mask_s2(img, ee))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )

    count = collection.size().getInfo()
    print(f"      Found {count} cloud-free scenes")

    if count == 0:
        print(f"      [WARN] No suitable scenes found — skipping")
        return None

    # ── 1. Best single scene ─────────────────────────────────────────────
    best_image = collection.first()
    best_image = add_spectral_indices(best_image, ee)

    if bands is None:
        bands = ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDBI", "NDWI", "EVI"]
    best_image = best_image.select(bands)

    scene_path = os.path.join(output_dir, f"{region_name}_{year}_best.tif")
    if not os.path.exists(scene_path):
        try:
            geemap.ee_export_image(
                best_image, filename=scene_path, scale=scale, region=roi, file_per_band=False
            )
            print(f"      [OK] Best scene → {os.path.basename(scene_path)}")
        except Exception as e:
            print(f"      [ERROR] Export failed: {e}")
            return None
    else:
        print(f"      [SKIP] {os.path.basename(scene_path)} already exists")

    # ── 2. Median composite ──────────────────────────────────────────────
    composite = collection.median()
    composite = add_spectral_indices(composite, ee)
    composite = composite.select(bands)

    composite_path = os.path.join(output_dir, f"{region_name}_{year}_median_composite.tif")
    if not os.path.exists(composite_path):
        try:
            geemap.ee_export_image(
                composite, filename=composite_path, scale=scale, region=roi, file_per_band=False
            )
            print(f"      [OK] Median composite → {os.path.basename(composite_path)}")
        except Exception as e:
            print(f"      [ERROR] Composite export failed: {e}")
    else:
        print(f"      [SKIP] {os.path.basename(composite_path)} already exists")

    # ── 3. Save metadata ─────────────────────────────────────────────────
    metadata = {
        "region": region_name,
        "description": region_config["description"],
        "center": {"lat": lat, "lon": lon},
        "buffer_km": region_config["buffer_km"],
        "year": year,
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "num_scenes": count,
        "bands": bands,
        "scale_m": scale,
        "cloud_threshold_pct": 15,
        "timestamp": datetime.now().isoformat(),
    }
    meta_path = os.path.join(output_dir, f"{region_name}_{year}_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="SatQuery Sentinel-2 Downloader (via Google Earth Engine)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--region",
        type=str,
        choices=list(REGIONS.keys()) + ["custom"],
        help="Predefined region name, or 'custom' with --lat/--lon",
    )
    parser.add_argument("--all-regions", action="store_true", help="Download all predefined regions")
    parser.add_argument("--lat", type=float, help="Latitude for custom region")
    parser.add_argument("--lon", type=float, help="Longitude for custom region")
    parser.add_argument("--name", type=str, default="custom", help="Name for custom region")
    parser.add_argument("--buffer-km", type=int, default=10, help="Buffer radius in km (default: 10)")
    parser.add_argument("--year", type=int, default=2024, help="Year to download (default: 2024)")
    parser.add_argument("--years", type=int, nargs="+", help="Multiple years for temporal analysis")
    parser.add_argument("--scale", type=int, default=10, help="Spatial resolution in meters (default: 10)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--list-regions", action="store_true", help="List predefined regions")

    args = parser.parse_args()

    if args.list_regions:
        print("\n  Predefined Regions:")
        print("  " + "─" * 60)
        for name, config in REGIONS.items():
            print(f"  {name:<22} ({config['lat']:.4f}, {config['lon']:.4f}) — {config['description']}")
        print()
        return

    ee, geemap = check_gee_deps()
    authenticate_gee(ee)

    output_dir = args.output_dir or str(
        Path(__file__).resolve().parent.parent / "sentinel2" / "india"
    )
    os.makedirs(output_dir, exist_ok=True)

    years = args.years or [args.year]

    if args.all_regions:
        regions_to_download = REGIONS
    elif args.region == "custom":
        if args.lat is None or args.lon is None:
            print("[ERROR] --lat and --lon are required for custom regions")
            return
        regions_to_download = {
            args.name: {
                "lat": args.lat, "lon": args.lon, "buffer_km": args.buffer_km,
                "description": f"Custom region at ({args.lat}, {args.lon})",
            }
        }
    elif args.region:
        regions_to_download = {args.region: REGIONS[args.region]}
    else:
        print("[ERROR] Specify --region, --all-regions, or --list-regions")
        return

    print(f"\n{'=' * 70}")
    print(f"  SatQuery Sentinel-2 Downloader")
    print(f"  Regions: {len(regions_to_download)} | Years: {years}")
    print(f"  Output: {output_dir}")
    print(f"{'=' * 70}")

    results = []
    for region_name, region_config in regions_to_download.items():
        for year in years:
            meta = download_region(ee, geemap, region_name, region_config, year, output_dir, scale=args.scale)
            if meta:
                results.append(meta)

    # Save overall summary
    summary_path = os.path.join(output_dir, "download_summary.json")
    with open(summary_path, "w") as f:
        json.dump({"downloads": results, "timestamp": datetime.now().isoformat()}, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  ✅ Downloaded {len(results)} scene sets")
    print(f"  📁 Output: {output_dir}")
    print(f"  📋 Summary: {summary_path}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
