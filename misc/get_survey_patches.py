import os
import csv
import time
import hashlib
import rasterio
import pystac_client

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from affine import Affine
from rasterio.warp import transform
from rasterio.windows import Window
from rasterio.transform import from_bounds
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from rtree import index as rtree_index
from shapely.geometry import Point, box


class SurveyProcessor:
    def __init__(
        self,
        geojson_path,
        catalog_url,
        patch_size=256,
        buffer=5000,
        resolution=0.5,
        epsg=3067,
        offset=3,
        # safe_margin=25,  # if you want a 50m buffer, or computed as (patch_size/2) * resolution
    ):
        self.geojson_path = geojson_path
        self.catalog_url = catalog_url
        self.patch_size = patch_size
        self.buffer = buffer
        self.resolution = resolution
        self.epsg = epsg
        self.survey_df = None
        self.catalog = None
        self.mapping_file = None
        self.offset = offset

        # Initialize spatial index and patch mapping for greedy assignment.
        self.patch_index = rtree_index.Index()
        self.extracted_patch_mapping = {}  # key: patch_id, value: (footprint, patch_filepath, patch_id)
        self.patch_id_counter = 0

    def load_survey_data(self, num_samples=None):
        gdf = gpd.read_file(self.geojson_path)

        if gdf.crs != "EPSG:4326":
            gdf = gdf.to_crs("EPSG:4326")

        gdf["x"] = gdf.geometry.x
        gdf["y"] = gdf.geometry.y

        if "survey_date" in gdf.columns:
            gdf["survey_date"] = pd.to_datetime(gdf["survey_date"], errors="coerce")
            gdf["year"] = gdf["survey_date"].dt.year

        self.survey_df = gdf.drop(columns="geometry")

        def generate_patch_id(row):
            unique_str = f"{row['x']}_{row['y']}_{row['survey_date']}"
            return hashlib.md5(unique_str.encode()).hexdigest()[:8]

        def add_patch_ids(df):
            df['patch_id'] = df.apply(generate_patch_id, axis=1)
            return df

        self.survey_df = add_patch_ids(self.survey_df)

        if num_samples:
            self.survey_df = self.survey_df.sample(n=num_samples, random_state=7).reset_index(drop=True)

        logger.info("Survey data loaded successfully.")

    def connect_to_catalog_with_retry(self, retries=3, delay=5):
        for attempt in range(retries):
            try:
                self.catalog = pystac_client.Client.open(self.catalog_url)
                logger.debug(f"Connected to catalog: {self.catalog.title}")
                return
            except pystac_client.exceptions.APIError as e:
                logger.error(f"Connection failed: {e}. Retrying {retries - attempt - 1} more times...")
                time.sleep(delay)
        raise ConnectionError(f"Failed to connect to STAC catalog after {retries} retries.")

    def search_catalog(self, lon, lat, year, collections):
        results = []
        try:
            for collection in collections:
                search = self.catalog.search(
                    intersects={"type": "Point", "coordinates": [lon, lat]},
                    collections=[collection],
                    datetime=f"{year-self.offset}-01-01/{year+self.offset}-12-31",
                )
                items = search.item_collection()
                
                if items:
                    results.append(items[0])  # Assume the first item is relevant
                    logger.info(f"Found item in collection {collection}.")
                else:
                    logger.debug(f"No items found in collection {collection}.")
        except pystac_client.exceptions.APIError as e:
            logger.error(f"STAC query failed for point ({lon}, {lat}): {e}")
        return results

    def extract_patch(self, lon, lat, raster_url, is_nir=False):
        with rasterio.open(raster_url) as src:
            lon_lat_crs = "EPSG:4326"  # WGS84
            raster_crs = src.crs
            x, y = rasterio.warp.transform(lon_lat_crs, raster_crs, [lon], [lat])
            x, y = x[0], y[0]

            py, px = src.index(x, y)

            px = max(0, min(px, src.width - 1))
            py = max(0, min(py, src.height - 1))

            window = Window(
                col_off=max(0, px - self.patch_size // 2),
                row_off=max(0, py - self.patch_size // 2),
                width=min(self.patch_size, src.width - px + self.patch_size // 2),
                height=min(self.patch_size, src.height - py + self.patch_size // 2),
            )

            patch = src.read(window=window)
            transform = src.window_transform(window)

            scale_factor_x = src.res[0] / self.resolution  # src.res[0] is the original x resolution
            scale_factor_y = src.res[1] / self.resolution  # src.res[1] is the original y resolution
            new_width = int(patch.shape[2] * scale_factor_x)
            new_height = int(patch.shape[1] * scale_factor_y)
            new_transform = transform * Affine.scale(1 / scale_factor_x, 1 / scale_factor_y)

            resampled_patch = np.empty((patch.shape[0], new_height, new_width), dtype=patch.dtype)
            for i in range(patch.shape[0]):
                resampled_patch[i], _ = rasterio.warp.reproject(
                    source=patch[i],
                    destination=resampled_patch[i],
                    src_transform=transform,
                    dst_transform=new_transform,
                    src_crs=src.crs,
                    dst_crs=src.crs,
                    resampling=rasterio.enums.Resampling.bilinear,
                )

            if is_nir:
                resampled_patch = resampled_patch[0:1, :, :].astype(np.uint8)  # Selects the first band (shape: (1, height, width))

            return resampled_patch, new_transform, src.crs

    def save_patch_as_tiff(self, patch, transform, crs, patch_filepath, band_descriptions):
        profile = {
            "driver": "GTiff",
            "height": patch.shape[1],
            "width": patch.shape[2],
            "count": patch.shape[0],
            "dtype": patch.dtype,
            "crs": crs,
            "transform": transform,
        }

        with rasterio.open(patch_filepath, "w", **profile) as dst:
            dst.write(patch)
            for i, description in enumerate(band_descriptions, start=1):
                dst.set_band_description(i, description)

        logger.debug(f"Patch saved to {patch_filepath} with band descriptions: {band_descriptions}")

    def create_extended_patch(self, lon, lat, items, patch_filepath):
        if len(items) != 2:
            raise ValueError("Exactly two items are required to create an extended patch.")

        asset_keys = [
            list(items[0].assets.keys())[0],
            list(items[1].assets.keys())[0],
        ]

        logger.debug(f"RGB href: {items[0].assets[asset_keys[0]].href}")
        logger.debug(f"NIR href: {items[1].assets[asset_keys[1]].href}")

        rgb_patch, rgb_transform, rgb_crs = self.extract_patch(lon, lat, items[0].assets[asset_keys[0]].href)
        nir_patch, nir_transform, nir_crs = self.extract_patch(lon, lat, items[1].assets[asset_keys[1]].href, is_nir=True)

        extended_patch = np.concatenate((rgb_patch, nir_patch), axis=0)  # Shape becomes (4, height, width)

        self.save_patch_as_tiff(
            extended_patch,
            rgb_transform,
            rgb_crs,
            patch_filepath,
            ["Red", "Green", "Blue", "NIR"],
        )

    def plot_patch(self, patch):
        norm_patch = (patch - np.nanmin(patch)) / (np.nanmax(patch) - np.nanmin(patch))
        plt.figure(figsize=(8, 8))
        plt.imshow(norm_patch.transpose(1, 2, 0))  # Assuming multi-band raster
        plt.title("Patch Centered at Specified Lat/Lon")
        plt.axis("off")
        plt.show()

    def process_survey_point(self, idx, patch_filepath, collections):
        if self.survey_df is None:
            raise ValueError("Survey data has not been loaded.")

        lon = self.survey_df["x"].iloc[idx]
        lat = self.survey_df["y"].iloc[idx]
        year = self.survey_df["year"].iloc[idx]
        patch_id = self.survey_df["patch_id"].iloc[idx]

        if pd.isna(lon) or pd.isna(lat) or pd.isna(year):
            logger.debug(f"Skipping survey point {idx} due to missing data: Lon={lon}, Lat={lat}, Year={year}")
            return

        logger.debug(f"Processing survey point {idx}: Lat={lat}, Lon={lon}, Year={year}")

        x_list, y_list = transform("EPSG:4326", f"EPSG:{self.epsg}", [lon], [lat])
        x, y = x_list[0], y_list[0]
        point_geom = Point(x, y)

        safe_margin = (self.patch_size / 2) * self.resolution

        point_bbox = (x - safe_margin, y - safe_margin, x + safe_margin, y + safe_margin)

        assigned_patch_filepath = None
        for numeric_patch_id in self.patch_index.intersection(point_bbox):
            footprint, patch_filename, existing_patch_id = self.extracted_patch_mapping[numeric_patch_id]
            minx, miny, maxx, maxy = footprint.bounds

            if (
                x - minx >= safe_margin
                and maxx - x >= safe_margin
                and y - miny >= safe_margin
                and maxy - y >= safe_margin
            ):
                assigned_patch_id = existing_patch_id
                assigned_patch_filepath = patch_filename
                logger.info(f"Survey point {existing_patch_id} assigned to existing patch {os.path.basename(patch_filename)} with safe margin.")
                break

        if assigned_patch_filepath is not None:
            self.record_mapping(patch_id, os.path.basename(assigned_patch_filepath), assigned_patch_id, lon, lat, year)
            return

        items = self.search_catalog(lon, lat, year, collections)
        if len(items) < 2:
            logger.debug(f"Skipping survey point {idx} due to insufficient data from collections.")
            return

        try:
            self.create_extended_patch(lon, lat, items, patch_filepath)
            self.record_mapping(patch_id, os.path.basename(patch_filepath), patch_id, lon, lat, year)
            logger.info(f"Extracted new patch for survey point {patch_id} as {patch_filepath}.")

            patch_extent = self.patch_size * self.resolution
            patch_footprint = box(x - patch_extent, y - patch_extent, x + patch_extent, y + patch_extent)

            numeric_patch_id = self.patch_id_counter
            self.patch_id_counter += 1
            self.patch_index.insert(numeric_patch_id, patch_footprint.bounds)
            self.extracted_patch_mapping[numeric_patch_id] = (patch_footprint, patch_filepath, patch_id)
        except Exception as e:
            logger.error(f"Failed to process survey point {idx} due to error: {e}")

    def record_mapping(self, sequence_num, patch_file, survey_idx, lon, lat, year):
        if not self.mapping_file:
            raise ValueError("Mapping file path is not set.")

        file_exists = os.path.isfile(self.mapping_file)

        with open(self.mapping_file, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(
                    [
                        "TreeID",
                        "Filename",
                        "PatchID",
                        "Longitude",
                        "Latitude",
                        "Year",
                    ]
                )
            writer.writerow([sequence_num, patch_file, survey_idx, lon, lat, year])

        logger.info(f"Metadata recorded: TreeID={sequence_num}, Filename={patch_file}")

    def setup_mapping_file(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        self.mapping_file = os.path.join(output_dir, "mapping.csv")
        if os.path.isfile(self.mapping_file):
            self.processed_sequences = pd.read_csv(self.mapping_file)["TreeID"].tolist()
            logger.info(f"Loaded {len(self.processed_sequences)} processed sequences from mapping file.")
        else:
            self.processed_sequences = []
            logger.info(f"No existing mapping file found. A new one will be created at {self.mapping_file}.")


def main():
    geojson_path = "/Users/anisr/Documents/Finland_survey/dead_trees_d10cm.geojson"
    output_dir = "/Users/anisr/Documents/Finland_survey"

    catalog_url = "https://paituli.csc.fi/geoserver/ogc/stac/v1"
    patch_size = 256
    buffer = 5000
    resolution = 0.25  # in meters
    epsg = 3067
    
    collections = [
            "nls_orthoimage_newest_at_paituli",
            "nls_false_color_orthoimage_newest_at_paituli",
            # "nls_orthoimage_at_paituli",
            # "nls_false_color_orthoimage_at_paituli",
        ]

    processor = SurveyProcessor(
        geojson_path=geojson_path,
        catalog_url=catalog_url,
        patch_size=patch_size,
        buffer=buffer,
        resolution=resolution,
        epsg=epsg,
    )

    processor.load_survey_data()
    # processor.load_survey_data(num_samples=2) # USE ONLY FOR DEBUGGING

    processor.connect_to_catalog_with_retry()

    processor.setup_mapping_file(output_dir)

    patches_dir = os.path.join(output_dir, "Images")

    os.makedirs(patches_dir, exist_ok=True)

    for idx, row in processor.survey_df.iterrows():
        logger.info(f"Processing {idx} out of {len(processor.survey_df)} ...")

        try:
            patch_id = row['patch_id']

            patch_filename = f"{patch_id}.tif"
            patch_filepath = os.path.join(output_dir, "Images", patch_filename)

            if os.path.exists(patch_filepath):
                logger.debug(f"File {patch_filename} already exists. Skipping survey point {patch_id}.")
                continue

            processor.process_survey_point(idx, patch_filepath, collections)

        except Exception as e:
            logger.error(f"Error processing survey point {patch_id}: {e}")


if __name__ == "__main__":
    main()

'''

Usage:

python misc/get_survey_patches.py

'''
